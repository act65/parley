locals {
  # Fixed internal IPs, known at plan time: node i -> cidrhost(subnet, 10 + i).
  # Every node gets the same full address list, in id order; no service discovery.
  node_ips       = [for i in range(var.n_nodes) : cidrhost(var.subnet_cidr, 10 + i)]
  node_addresses = join(",", [for ip in local.node_ips : "${ip}:${var.node_port}"])

  node_tag = "${var.name_prefix}-node"

  # Results land under gs://<bucket>/<run_id>/; a new run_id is drawn whenever the
  # run definition changes, so re-applies never mix outputs of different runs.
  run_id         = "run-${random_id.run.hex}"
  results_prefix = "gs://${google_storage_bucket.results.name}/${local.run_id}"

  # Hard cap on VM lifetime (install + run + upload), enforced by GCP itself.
  max_run_seconds = (var.node_timeout_minutes + 30) * 60

  apis = [
    "compute.googleapis.com",
    "iam.googleapis.com",
    "iap.googleapis.com",
    "logging.googleapis.com",
    "storage.googleapis.com",
  ]
}

# --- APIs ------------------------------------------------------------------

resource "google_project_service" "apis" {
  for_each = toset(local.apis)

  service = each.value
  # Leave APIs on at destroy: disabling them can break other things in the project
  # and re-enabling is slow. They cost nothing while unused.
  disable_on_destroy = false
}

# --- Identity --------------------------------------------------------------

resource "random_id" "bucket_suffix" {
  byte_length = 4
}

resource "random_id" "run" {
  byte_length = 3
  keepers = {
    git_ref         = var.git_ref
    repo_url        = var.repo_url
    n_nodes         = var.n_nodes
    topology        = var.topology
    n_rounds        = var.n_rounds
    dataset         = var.dataset
    extra_overrides = var.extra_overrides
    machine_type    = var.machine_type
  }
}

resource "google_service_account" "node" {
  account_id   = "${var.name_prefix}-node"
  display_name = "parley node VMs (writes results to the run bucket, writes logs)"

  depends_on = [google_project_service.apis]
}

# Logs only; no other project-level role.
resource "google_project_iam_member" "node_log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.node.email}"
}

# --- Results bucket --------------------------------------------------------

resource "google_storage_bucket" "results" {
  # Bucket names are global: derive from project + random suffix (max 63 chars).
  name     = substr("${var.project_id}-${var.name_prefix}-results-${random_id.bucket_suffix.hex}", 0, 63)
  location = var.region

  force_destroy               = true # `terraform destroy` also deletes the results; fetch them first.
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  depends_on = [google_project_service.apis]
}

# Create-only on this one bucket: nodes can upload, not read, list or delete.
resource "google_storage_bucket_iam_member" "node_writer" {
  bucket = google_storage_bucket.results.name
  role   = "roles/storage.objectCreator"
  member = "serviceAccount:${google_service_account.node.email}"
}

# --- Network ---------------------------------------------------------------

resource "google_compute_network" "vpc" {
  name                    = "${var.name_prefix}-vpc"
  auto_create_subnetworks = false

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "nodes" {
  name          = "${var.name_prefix}-subnet"
  region        = var.region
  network       = google_compute_network.vpc.id
  ip_cidr_range = var.subnet_cidr

  # Reach GCS and other Google APIs without external IPs and without NAT charges.
  private_ip_google_access = true
}

# Outbound internet (apt, GitHub, PyPI, dataset download) for VMs without
# external IPs. Nothing can connect in through NAT.
resource "google_compute_router" "router" {
  name    = "${var.name_prefix}-router"
  region  = var.region
  network = google_compute_network.vpc.id
}

resource "google_compute_router_nat" "nat" {
  name                               = "${var.name_prefix}-nat"
  router                             = google_compute_router.router.name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "LIST_OF_SUBNETWORKS"

  subnetwork {
    name                    = google_compute_subnetwork.nodes.id
    source_ip_ranges_to_nat = ["ALL_IP_RANGES"]
  }

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

# The node port, only from other nodes.
resource "google_compute_firewall" "node_port_internal" {
  name      = "${var.name_prefix}-allow-node-port"
  network   = google_compute_network.vpc.name
  direction = "INGRESS"

  allow {
    protocol = "tcp"
    ports    = [tostring(var.node_port)]
  }

  source_tags = [local.node_tag]
  target_tags = [local.node_tag]
}

# SSH only through Identity-Aware Proxy (`gcloud compute ssh --tunnel-through-iap`).
# 35.235.240.0/20 is the fixed range IAP TCP forwarding connects from.
resource "google_compute_firewall" "ssh_iap" {
  name      = "${var.name_prefix}-allow-ssh-iap"
  network   = google_compute_network.vpc.name
  direction = "INGRESS"

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }

  source_ranges = ["35.235.240.0/20"]
  target_tags   = [local.node_tag]
}

# --- Nodes -----------------------------------------------------------------

resource "google_compute_instance" "node" {
  count = var.n_nodes

  name         = format("%s-node-%02d", var.name_prefix, count.index)
  machine_type = var.machine_type
  zone         = var.zone
  tags         = [local.node_tag]

  labels = {
    app     = "parley"
    run     = local.run_id
    node_id = tostring(count.index)
  }

  boot_disk {
    initialize_params {
      image = var.image
      size  = var.disk_size_gb
      type  = "pd-balanced"
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.nodes.id
    network_ip = local.node_ips[count.index]
    # No access_config block: no external IP. Outbound traffic goes through Cloud NAT.
  }

  scheduling {
    provisioning_model          = var.use_spot ? "SPOT" : "STANDARD"
    preemptible                 = var.use_spot
    automatic_restart           = false
    on_host_maintenance         = var.use_spot ? "TERMINATE" : "MIGRATE"
    instance_termination_action = "STOP"

    # Backstop: GCP stops the VM after this long even if the script hangs.
    max_run_duration {
      seconds = local.max_run_seconds
    }
  }

  service_account {
    email = google_service_account.node.email
    # Access is limited by the service account's IAM roles, not by scopes.
    scopes = ["cloud-platform"]
  }

  shielded_instance_config {
    enable_secure_boot = true
  }

  metadata = {
    enable-oslogin = "TRUE"
  }

  metadata_startup_script = templatefile("${path.module}/node-startup.sh.tftpl", {
    node_id              = count.index
    node_addresses       = local.node_addresses
    topology             = var.topology
    n_rounds             = var.n_rounds
    dataset              = var.dataset
    fetch_femnist        = var.dataset == "femnist" && !(var.topology == "star" && count.index == 0)
    extra_overrides      = var.extra_overrides
    repo_url             = var.repo_url
    git_ref              = var.git_ref
    uv_version           = var.uv_version
    results_prefix       = local.results_prefix
    node_timeout_minutes = var.node_timeout_minutes
    shutdown_when_done   = var.shutdown_when_done
  })

  # Nodes need NAT for installs and IAM for uploads before their scripts run.
  depends_on = [
    google_compute_router_nat.nat,
    google_storage_bucket_iam_member.node_writer,
    google_project_iam_member.node_log_writer,
    google_compute_firewall.node_port_internal,
  ]
}

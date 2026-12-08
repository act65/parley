# --- Where ---------------------------------------------------------------

variable "project_id" {
  description = "GCP project to deploy into. A dedicated project is recommended (see README)."
  type        = string
}

variable "region" {
  description = "Region for the subnet, Cloud NAT and the results bucket."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone for the node VMs (must be in var.region)."
  type        = string
  default     = "us-central1-a"
}

variable "name_prefix" {
  description = "Prefix for every resource name. Change it to run two deployments in one project."
  type        = string
  default     = "parley"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,19}$", var.name_prefix))
    error_message = "The name_prefix must be 1-20 chars of lowercase letters, digits and '-', starting with a letter."
  }
}

# --- Machines ------------------------------------------------------------

variable "n_nodes" {
  description = "Number of nodes (one VM each). Node ids are 0..n_nodes-1; in a star topology node 0 is the server."
  type        = number
  default     = 4

  validation {
    condition     = var.n_nodes >= 2 && var.n_nodes <= 200 && floor(var.n_nodes) == var.n_nodes
    error_message = "The n_nodes must be an integer between 2 and 200."
  }
}

variable "machine_type" {
  description = "Machine type for every node. CPU-only; JAX runs on CPU."
  type        = string
  default     = "e2-standard-2"
}

variable "use_spot" {
  description = "Use Spot VMs (much cheaper, but GCP may preempt them; a preempted node stalls the run)."
  type        = bool
  default     = true
}

variable "disk_size_gb" {
  description = "Boot disk size per node in GB (pd-balanced)."
  type        = number
  default     = 20
}

variable "image" {
  description = "Boot image. The startup script assumes Debian/Ubuntu (apt) with the Google Cloud CLI preinstalled, as on the debian-cloud images."
  type        = string
  default     = "debian-cloud/debian-12"
}

variable "subnet_cidr" {
  description = "CIDR of the dedicated subnet. Node i gets the fixed address cidrhost(subnet_cidr, 10 + i)."
  type        = string
  default     = "10.10.0.0/24"
}

# --- What to run ---------------------------------------------------------

variable "repo_url" {
  description = "HTTPS URL of the git repository to install (must be clonable without credentials)."
  type        = string

  validation {
    condition     = can(regex("^https://[^'\\s]+$", var.repo_url))
    error_message = "The repo_url must be an https:// URL without quotes or whitespace."
  }
}

variable "git_ref" {
  description = "Branch, tag or full commit SHA to check out. A commit SHA makes the run reproducible."
  type        = string
  default     = "main"

  validation {
    condition     = can(regex("^[A-Za-z0-9._/-]+$", var.git_ref))
    error_message = "The git_ref may only contain letters, digits, '.', '_', '/' and '-'."
  }
}

variable "uv_version" {
  description = "uv version to install (e.g. \"0.9.5\"). Empty string installs the latest release."
  type        = string
  default     = ""

  validation {
    condition     = can(regex("^[0-9.]*$", var.uv_version))
    error_message = "The uv_version must be empty or a version number such as 0.9.5."
  }
}

variable "node_port" {
  description = "TCP port every node listens on. Opened only between nodes inside the subnet."
  type        = number
  default     = 8000

  validation {
    condition     = var.node_port >= 1024 && var.node_port <= 65535
    error_message = "The node_port must be an unprivileged port (1024-65535)."
  }
}

variable "topology" {
  description = "Communication topology, passed as topology.name."
  type        = string
  default     = "star"

  validation {
    condition     = contains(["star", "ring", "complete"], var.topology)
    error_message = "The topology must be one of: star, ring, complete."
  }
}

variable "n_rounds" {
  description = "Number of communication rounds; every node exits after this many."
  type        = number
  default     = 50

  validation {
    condition     = var.n_rounds >= 1 && floor(var.n_rounds) == var.n_rounds
    error_message = "The n_rounds must be a positive integer."
  }
}

variable "dataset" {
  description = "Hydra data config, passed as data=<dataset>. \"femnist\" also downloads FEMNIST onto every data-holding node (all nodes except the star server). Empty string passes no data override and downloads nothing."
  type        = string
  default     = "femnist"

  validation {
    condition     = can(regex("^[A-Za-z0-9_-]*$", var.dataset))
    error_message = "The dataset must be a hydra config name (letters, digits, '_' and '-') or empty."
  }
}

variable "extra_overrides" {
  description = "Extra hydra overrides appended to every node's command, e.g. \"seed=1 trainer.lr=0.01\". Inserted verbatim into a bash array, so single-quote any override containing spaces, brackets or '$'."
  type        = string
  default     = ""
}

# --- Safety nets ---------------------------------------------------------

variable "node_timeout_minutes" {
  description = "Kill the node process after this many minutes, then still upload the log and power off."
  type        = number
  default     = 120

  validation {
    condition     = var.node_timeout_minutes >= 5 && floor(var.node_timeout_minutes) == var.node_timeout_minutes
    error_message = "The node_timeout_minutes must be an integer >= 5."
  }
}

variable "shutdown_when_done" {
  description = "Power each VM off after it uploads its results, so a forgotten deployment stops billing compute."
  type        = bool
  default     = true
}

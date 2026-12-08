# Multi-machine run on GCP (Terraform)

This optional path runs one `parley` node per VM on Google Cloud, with the nodes talking over HTTP on a
private network. The main way to reproduce results is the local one (see the repo README). Use
this path to show that the same code works on separate machines.

Each VM, on first boot:

1. installs `git` and [uv](https://docs.astral.sh/uv/), then checks out `repo_url` at `git_ref` and
   installs it from `uv.lock` (`uv sync --frozen`);
2. if `dataset = "femnist"`, downloads FEMNIST with `scripts/get_femnist.py` (on data-holding nodes
   only; the star server skips it);
3. runs
   `python -m parley.node node.id=<i> node.addresses=[ip0:port,...] topology.name=<t> n_rounds=<n> results_dir=/opt/parley/results data=<dataset> <extra_overrides>`
   under a timeout (`node_timeout_minutes`);
4. uploads `node-<i>.json`, `node-<i>.log` and `node-<i>.status.json` (exit status and git commit)
   to `gs://<bucket>/<run_id>/`, even if a step failed;
5. **powers itself off**, so a forgotten deployment stops billing for compute (disks still bill a
   little; see costs below).

## What gets created

| Resource | Why |
|---|---|
| VPC `parley-vpc` + subnet `10.10.0.0/24` | Isolated from anything else in the project. Private Google Access is on, so GCS uploads skip NAT. |
| `n_nodes` VMs, no external IPs | Node *i* has the fixed IP `cidrhost(subnet, 10+i)`, e.g. `10.10.0.10`, `10.10.0.11`, ... Terraform knows the full `node.addresses` list at plan time, so no service discovery is needed. |
| Cloud Router + Cloud NAT | Outbound-only internet for apt, GitHub, PyPI and the dataset download. |
| Firewall: `node_port` from nodes only | Source and target are the `parley-node` network tag, so nothing outside the subnet can reach a node. |
| Firewall: SSH from `35.235.240.0/20` only | This is Google's IAP range. SSH works only through `gcloud compute ssh --tunnel-through-iap`; port 22 is not open to the internet. |
| GCS bucket `<project>-parley-results-<random>` | Holds the results. `force_destroy = true`: **`terraform destroy` deletes the results too**, so fetch them first. |
| Service account `parley-node` | Least privilege: `roles/storage.objectCreator` on the results bucket only (it can upload but cannot read, list or delete) plus `roles/logging.logWriter`. |
| APIs | compute, iam, iap, logging, storage (left enabled on destroy). |

**Design choices**

- **Cloud NAT instead of external IPs.** The two cost about the same, since with NAT you pay per VM-hour plus
  per GiB processed (see below). NAT is the better option because no VM is reachable from the internet, and
  it still works in organisations that forbid external VM IPs
  (`constraints/compute.vmExternalIpAccess`). The cost is a few more resources and $0.045/GiB on the
  install download. If you want external IPs instead, add `access_config {}` to the
  `network_interface` in `main.tf` and delete the router and NAT.
- **Spot VMs by default** (`use_spot = true`) cost about 70% less. The risk is preemption. A
  preempted node stops, and its peers may then wait on it until `node_timeout_minutes` runs out. For
  short CPU runs this rarely happens, but if a result matters, rerun with `use_spot = false`.
- **Three ways to stop paying for compute.** (1) Each VM powers off after uploading its results.
  (2) `timeout` kills a node that runs past `node_timeout_minutes`, and the VM still uploads and
  powers off. (3) GCP's own `max_run_duration` stops the VM at `node_timeout_minutes + 30` minutes
  even if the script hangs.
- **The run happens only once per VM.** After one attempt the script leaves `/var/lib/parley/done`
  behind. If you restart a VM by hand (e.g. to debug it), it neither reruns the node nor powers off.
  Changing any run variable and running `terraform apply` again replaces the VMs and starts a new
  run under a new `run_id`.

## Prerequisites

- [Terraform](https://developer.hashicorp.com/terraform/install) >= 1.5 (tested with 1.13, provider
  `hashicorp/google` 7.x, pinned in `.terraform.lock.hcl`).
- [gcloud CLI](https://cloud.google.com/sdk/docs/install).
- A GCP project with billing enabled where you are Owner, or have enough rights to create networks,
  VMs, buckets, service accounts and IAM bindings.
- **vCPU quota** of at least `n_nodes x vCPUs per machine` in the region. The default is
  4 x e2-standard-2 = 8 vCPUs. New projects usually allow 8-24 `CPUS` per region and may also have
  a lower `CPUS_ALL_REGIONS` cap. Spot VMs count against `PREEMPTIBLE_CPUS` when that quota is
  set, and against `CPUS` otherwise. To check:
  `gcloud compute regions describe us-central1 --project <id> --format="table(quotas.metric,quotas.limit,quotas.usage)" | grep -i cpus`.
  To request more, use IAM & Admin > Quotas.
- The repo must be clonable over HTTPS without credentials (i.e. public), and `git_ref` must
  contain `parley.node` (and `scripts/get_femnist.py` if you use FEMNIST).

## Step by step

1. **Create a separate project (recommended).** This keeps the run away from your other resources and
   quotas (for example, a dev project that caps running vCPUs), makes the bill easy to read, and lets
   you delete everything by deleting the project.
   ```bash
   gcloud projects create my-parley-run-123456
   gcloud billing accounts list
   gcloud billing projects link my-parley-run-123456 --billing-account XXXXXX-XXXXXX-XXXXXX
   ```
   Consider setting a budget alert on the project (Billing > Budgets & alerts).
2. **Authenticate Terraform:**
   ```bash
   gcloud auth login                       # for gcloud itself (results, ssh)
   gcloud auth application-default login   # credentials Terraform uses
   ```
3. **Configure:**
   ```bash
   cd deploy/gcp
   cp terraform.tfvars.example terraform.tfvars   # git-ignored
   $EDITOR terraform.tfvars                       # project_id, git_ref (use a commit SHA), n_nodes, ...
   ```
4. **Create and run.** Terraform first enables the APIs. On a brand-new project this can take a
   minute, and a first `apply` occasionally fails while they propagate; if so, run it again.
   ```bash
   terraform init
   terraform plan      # review: n_nodes VMs, network, NAT, bucket, service account
   terraform apply     # or: make up
   ```
   The nodes start working as soon as they boot. Installing takes about 3-5 minutes, then the run
   lasts as long as `n_rounds` takes.
5. **Wait until every VM has powered off** (status `TERMINATED`):
   ```bash
   make wait           # or: eval "$(terraform output -raw status_command)"
   ```
6. **Fetch results:**
   ```bash
   terraform output -raw fetch_results_command   # prints: mkdir -p results && gcloud storage cp -r gs://.../run-xxxxxx results/
   make results                                  # same thing
   ```
   Each node gives you `node-<i>.json` (its results), `node-<i>.log` (the full startup-script log)
   and `node-<i>.status.json` (exit status, 124 meaning a timeout, and the exact git commit).
7. **Destroy everything** (this also deletes the bucket and the results in it):
   ```bash
   terraform destroy   # or: make down
   ```
   If you created a project just for this, `gcloud projects delete <id>` also removes anything left over.

Run `make check` to run `terraform fmt -check` and `terraform validate` without touching the cloud.

## Cost estimate

**Prices used.** These are Google Cloud list prices for `us-central1` in USD, as published on
cloud.google.com/compute/vm-instance-pricing, /compute/disks-image-pricing and /nat/pricing.
They were not re-checked when this was written. Spot prices can change up to once a month, so check
the [pricing calculator](https://cloud.google.com/products/calculator) before a large run.

| Item | Price |
|---|---|
| e2-standard-2 (2 vCPU, 8 GB), on demand | $0.0670 / h |
| e2-standard-2, Spot | about $0.020 / h (about 70% off; it varies) |
| pd-balanced boot disk | $0.10 / GB-month, so 20 GB = $2.00 / 730 h = $0.0027 / h |
| Cloud NAT gateway | $0.0014 / VM-hour (for up to 32 VMs) |
| Cloud NAT data processing | $0.045 / GiB |
| GCS storage, IAP tunnelling, firewall rules, internal traffic within a zone | free or negligible here |

**Per hour, default 4 Spot nodes:**

```
compute  4 x $0.020   = $0.080
disks    4 x $0.0027  = $0.011
NAT      4 x $0.0014  = $0.006
                        ------
                        ~$0.10 / hour       (on demand: 4 x $0.067 + 0.011 + 0.006 = ~$0.29 / hour)
```

**One-off install traffic through NAT:** jax, flax, optax and so on come to roughly 0.5 GiB per node,
and FEMNIST adds roughly 0.5-1 GiB per data node. For 4 nodes that is at most about 4 x 1.5 GiB x $0.045, or
**about $0.27**. Uploads to GCS go over Private Google Access and do not pass through NAT.

**A typical run** (4 Spot nodes, about 5 min install plus about 1 h of training, rounded up to 1.5 h):
`1.5 h x $0.10 + $0.27 = about $0.42`. The same run on demand costs about `1.5 x $0.29 + 0.27 = about $0.71`.
Scaling is roughly linear: 16 Spot nodes for 1.5 h comes to about $1.60.

**If you forget to destroy:** the VMs have powered off and are not billed for compute, but their
disks still cost 4 x $0.0027 x 730 h, about **$8 per month** for 4 nodes. Run `terraform destroy`.

## Troubleshooting

**See what a node is doing.** The startup script writes to the serial console and to
`/var/log/parley-node.log`. Every line it writes starts with `parley`.
```bash
terraform output -raw serial_log_command | sh            # node 0; edit the VM name for others
gcloud compute instances get-serial-port-output parley-node-02 --zone us-central1-a | grep -E 'parley|startup-script'
```
You can also open Cloud Logging and filter on `resource.type="gce_instance"` and "startup-script".

**SSH in** (only works through IAP and only while the VM is running):
```bash
gcloud compute ssh parley-node-01 --zone us-central1-a --tunnel-through-iap
sudo tail -f /var/log/parley-node.log
sudo journalctl -u google-startup-scripts.service
```
If IAP refuses the connection, your account needs `roles/iap.tunnelResourceAccessor` (Owner already
has it). The firewall rule `parley-allow-ssh-iap` must also exist.

**A VM powered off before you could look.** Start it again with
`gcloud compute instances start parley-node-01 --zone ...`. Because `/var/lib/parley/done` exists, the
script exits at once, so the VM stays up for inspection. Stop it again when you are done, or
destroy the deployment.

**Common failures:**

- *`Quota 'CPUS' exceeded`* (or `PREEMPTIBLE_CPUS` / `CPUS_ALL_REGIONS`): lower `n_nodes`, pick a
  different region, or request more quota.
- *`ZONE_RESOURCE_POOL_EXHAUSTED` / no Spot capacity:* change `zone`, or set `use_spot = false`.
- *Node log ends in `exit status 124`:* the node hit `node_timeout_minutes`. Usually one peer died
  or was preempted (check every node's `status.json` and log), or `n_rounds` takes longer than the
  timeout allows.
- *`git fetch` fails:* the repo is private, or `git_ref` does not exist. A commit SHA must be the
  full 40 characters.
- *Uploads fail with 403:* the service account can only create objects, not overwrite them. Uploads
  only fail like this if the same `run_id` is reused for a second attempt. Apply with a changed
  variable to get a new `run_id`, or destroy and re-create.
- *Nothing in the bucket and the VM is still `RUNNING`:* the node is still running. Wait, or read the
  serial log.

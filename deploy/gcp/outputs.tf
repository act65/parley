output "project_id" {
  description = "Project the run is deployed in."
  value       = var.project_id
}

output "run_id" {
  description = "Identifier of this run; VMs carry it as label run=<run_id>, results live under <bucket>/<run_id>/."
  value       = local.run_id
}

output "node_internal_ips" {
  description = "Fixed internal IP of each node, in node-id order."
  value       = local.node_ips
}

output "node_addresses" {
  description = "The node.addresses list every node receives."
  value       = "[${local.node_addresses}]"
}

output "node_names" {
  description = "VM names, in node-id order."
  value       = google_compute_instance.node[*].name
}

output "bucket_url" {
  description = "Results bucket."
  value       = google_storage_bucket.results.url
}

output "results_url" {
  description = "Where this run's node-<id>.json, .log and .status.json files are uploaded."
  value       = local.results_prefix
}

output "fetch_results_command" {
  description = "Paste to download this run's results into ./results/."
  value       = "mkdir -p results && gcloud storage cp -r ${local.results_prefix} results/"
}

output "status_command" {
  description = "Paste to see which VMs are still running (TERMINATED = finished and powered off)."
  value       = "gcloud compute instances list --project ${var.project_id} --filter='labels.run=${local.run_id}' --format='table(name,status,networkInterfaces[0].networkIP)'"
}

output "serial_log_command" {
  description = "Paste to read node 0's startup-script output from the serial console (change the name for other nodes)."
  value       = "gcloud compute instances get-serial-port-output ${google_compute_instance.node[0].name} --project ${var.project_id} --zone ${var.zone} | grep parley"
}

output "ssh_command" {
  description = "Paste to SSH into node 0 through IAP (no public SSH is open)."
  value       = "gcloud compute ssh ${google_compute_instance.node[0].name} --project ${var.project_id} --zone ${var.zone} --tunnel-through-iap"
}

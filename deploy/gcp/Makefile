# Thin wrapper around terraform/gcloud. Run from deploy/gcp/. See README.md.
TF ?= terraform

.PHONY: help init check plan up status wait results down

help:
	@echo "make up       create network, bucket and node VMs; the run starts on boot"
	@echo "make status   list this run's VMs (TERMINATED = finished and powered off)"
	@echo "make wait     block until every node VM has powered off"
	@echo "make results  download this run's results into ./results/"
	@echo "make down     destroy everything, including the bucket (fetch results first)"

init:
	$(TF) init

check: init
	$(TF) fmt -check
	$(TF) validate

plan: init
	$(TF) plan

up: init
	$(TF) apply

status:
	@eval "$$($(TF) output -raw status_command)"

# Polls once a minute until no VM of this run is RUNNING/STAGING/PROVISIONING.
wait:
	@filter="labels.run=$$($(TF) output -raw run_id) AND status!=TERMINATED"; \
	project=$$($(TF) output -raw project_id); \
	while n=$$(gcloud compute instances list --project "$$project" --filter="$$filter" --format='value(name)' | wc -l); [ "$$n" -gt 0 ]; do \
		echo "$$(date +%T) $$n node(s) still running"; sleep 60; \
	done; echo "all nodes have powered off; run 'make results'"

results:
	mkdir -p results
	gcloud storage cp -r "$$($(TF) output -raw results_url)" results/

down:
	$(TF) destroy

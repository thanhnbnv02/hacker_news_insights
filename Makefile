# Cloud settings (GCP_PROJECT, GCP_REGION, BUCKET_NAME, ...) come from .env.
# Make reads it as Make syntax: no inline comments, and no $VAR references inside values.
-include .env

IMAGE_NAME ?= hn-insights
KIND ?= lightgbm_extended

.PHONY: test score-new train card run-api build-docker-local docker-run run-demo frontend-requirements

# Export the Streamlit frontend dependencies for Streamlit Community Cloud.
frontend-requirements:
	uv export --only-group frontend --no-hashes --no-emit-project -o frontend/requirements.txt

test:
	uv run pytest -q

# Daily job: fetch new stories, refresh unsettled points, score, store in raw_data/serving/.
score-new:
	uv run python -m hacker_news_insights.serving.score_new

# Retrain a model kind from code and write its card (models/$(KIND)/).
train:
	uv run python -m hacker_news_insights.serving.train $(KIND)

# Re-card a model already saved in models/$(KIND)/ (threshold, base_value, model_version).
card:
	uv run python -m hacker_news_insights.serving.model_card $(KIND)

run-api:
	uv run uvicorn api.fast:app --reload

build-docker-local:
	docker build -t "$(IMAGE_NAME)" .

# The API reads the job's files, mounted read-only.
docker-run:
	docker run --rm -p 127.0.0.1:8080:8080 \
		-e OPENROUTER_API_KEY \
		-v "$(CURDIR)/raw_data/serving:/app/raw_data/serving:ro" "$(IMAGE_NAME)"

run-demo:
	uv run --with streamlit streamlit run demo/app.py

# ---- Cloud (Phase 2) ----
GAR_IMAGE_NAME = $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/$(DOCKER_REPO_NAME)/$(IMAGE_NAME)
SERVING_GCS_URI = gs://$(BUCKET_NAME)/serving
# One local job run peaked at 1.35 GB RSS (2026-12-04); about 3x headroom.
JOB_MEMORY ?= 4Gi
# /ask is public and each call spends OpenRouter credit; few instances bound how fast abuse can spend it.
API_MAX_INSTANCES ?= 2
ADC_FILE = $(HOME)/.config/gcloud/application_default_credentials.json

.PHONY: create-repo create-bucket create-secret upload-serving-data docker-run-gcs \
	build-docker-cloud push-docker deploy-api deploy-job run-job schedule-job

create-repo:
	gcloud artifacts repositories create $(DOCKER_REPO_NAME) \
		--repository-format=docker --location=$(GCP_REGION)

create-bucket:
	gcloud storage buckets create gs://$(BUCKET_NAME) --location=$(GCP_REGION)

# One-time: store $OPENROUTER_API_KEY (exported in your shell) in Secret Manager and let the
# default Compute Engine service account, which runs the API and the job, read it.
create-secret:
	printf %s "$$OPENROUTER_API_KEY" | gcloud secrets create openrouter-api-key --data-file=-
	gcloud secrets add-iam-policy-binding openrouter-api-key \
		--member "serviceAccount:$$(gcloud projects describe $(GCP_PROJECT) --format='value(projectNumber)')-compute@developer.gserviceaccount.com" \
		--role roles/secretmanager.secretAccessor

# One-time: the bucket's starting state is the local job output.
upload-serving-data:
	gcloud storage cp raw_data/serving/stories.parquet raw_data/serving/predictions.parquet \
		$(SERVING_GCS_URI)/

# The local image reading the bucket, with your ADC credentials mounted read-only.
docker-run-gcs:
	docker run --rm -p 127.0.0.1:8080:8080 \
		-v "$(ADC_FILE):/tmp/adc.json:ro" \
		-e GOOGLE_APPLICATION_CREDENTIALS=/tmp/adc.json \
		-e GOOGLE_CLOUD_PROJECT=$(GCP_PROJECT) \
		-e OPENROUTER_API_KEY \
		-e SERVING_URI=$(SERVING_GCS_URI) "$(IMAGE_NAME)"

# Cloud Run runs amd64; the Mac is arm64.
build-docker-cloud:
	docker build --platform linux/amd64 -t $(GAR_IMAGE_NAME):prod .

push-docker:
	docker push $(GAR_IMAGE_NAME):prod

deploy-api:
	gcloud run deploy $(CLOUD_RUN_SERVICE) --image $(GAR_IMAGE_NAME):prod \
		--region $(GCP_REGION) --memory 2Gi --allow-unauthenticated \
		--max-instances $(API_MAX_INSTANCES) \
		--set-env-vars SERVING_URI=$(SERVING_GCS_URI) \
		--set-secrets OPENROUTER_API_KEY=openrouter-api-key:latest

deploy-job:
	gcloud run jobs deploy $(CLOUD_RUN_JOB) --image $(GAR_IMAGE_NAME):prod \
		--region $(GCP_REGION) --command python \
		--args=-m,hacker_news_insights.serving.score_new \
		--memory $(JOB_MEMORY) --cpu 4 --task-timeout 3600 --max-retries 1 \
		--set-env-vars SERVING_URI=$(SERVING_GCS_URI) \
		--set-secrets OPENROUTER_API_KEY=openrouter-api-key:latest

run-job:
	gcloud run jobs execute $(CLOUD_RUN_JOB) --region $(GCP_REGION) --wait

# Daily at 06:00 UTC, run as the default Compute Engine service account.
schedule-job:
	gcloud scheduler jobs create http score-new-daily --location $(GCP_REGION) \
		--schedule "0 6 * * *" --time-zone Etc/UTC --http-method POST \
		--uri https://run.googleapis.com/v2/projects/$(GCP_PROJECT)/locations/$(GCP_REGION)/jobs/$(CLOUD_RUN_JOB):run \
		--oauth-service-account-email \
		"$$(gcloud projects describe $(GCP_PROJECT) --format='value(projectNumber)')-compute@developer.gserviceaccount.com"

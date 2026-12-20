# Cloud settings (GCP_PROJECT, GCP_REGION, BUCKET_NAME, ...) come from .env.
# Make reads it as Make syntax: no inline comments, and no $VAR references inside values.
-include .env

IMAGE_NAME ?= hn-insights
KIND ?= lightgbm_extended

SAMPLE_URI = sample_data/serving

.PHONY: test run-local run-streamlit snapshot record-answers score-new train card run-api run-web test-web build-web-local docker-run-web check-web \
	build-docker-local docker-run run-demo frontend-requirements

# Export the Streamlit frontend dependencies for Streamlit Community Cloud.
frontend-requirements:
	uv export --only-group frontend --no-hashes --no-emit-project -o frontend/requirements.txt

# The web app (http://localhost:5173) over the sample data in git. No cloud account or key needed.
# Ctrl-C stops both the API and the web app.
run-local:
	@if curl -s -o /dev/null http://localhost:8000; then \
		echo "Port 8000 is already in use: stop what runs there first."; exit 1; fi
	cd web && npm install
	@SERVING_URI=$(SAMPLE_URI) uv run --no-dev uvicorn api.fast:app --port 8000 & api=$$!; \
	trap 'kill $$api 2>/dev/null' EXIT; trap 'exit 130' INT TERM; \
	until curl -s -o /dev/null http://localhost:8000; do \
		kill -0 $$api 2>/dev/null || { echo "The API did not start."; exit 1; }; sleep 0.5; done; \
	cd web && npm run dev

# The older Streamlit app, over an API on :8000 (run-local or run-api). Set HN_API_URL for another one.
run-streamlit:
	uv run --no-dev --group frontend streamlit run frontend/app.py

test:
	uv run pytest -q

# Daily job: fetch new stories, refresh unsettled points, score, store in raw_data/serving/.
score-new:
	uv run python -m hacker_news_insights.serving.score_new

# Cut the files from download-serving-data down to the sample in git (sample_data/serving/).
snapshot:
	uv run python -m hacker_news_insights.serving.snapshot

# Record answers to the suggested questions over the sample. Paid: one OpenRouter call per question.
record-answers:
	SERVING_URI=$(SAMPLE_URI) uv run python -m api.record_answers

# Retrain a model kind from code and write its card (models/$(KIND)/).
train:
	uv run python -m hacker_news_insights.serving.train $(KIND)

# Re-card a model already saved in models/$(KIND)/ (threshold, base_value, model_version).
card:
	uv run python -m hacker_news_insights.serving.model_card $(KIND)

run-api:
	uv run uvicorn api.fast:app --reload

# The web front-end (web/), proxying /api to run-api on :8000.
run-web:
	cd web && npm install && npm run dev

test-web:
	cd web && npm install && npm test

# ---- Web front-end image: nginx serving web/ and forwarding a read-only set of /api calls ----
WEB_IMAGE_NAME ?= hn-web
WEB_SERVICE ?= hn-web
# Where docker-run-web forwards /api: the local API (make run-api) by default, or the cloud URL.
WEB_API_URL ?= http://host.docker.internal:8000

build-web-local:
	docker build -t "$(WEB_IMAGE_NAME)" web/

docker-run-web:
	docker run --rm -p 127.0.0.1:8081:8080 -e API_URL=$(WEB_API_URL) "$(WEB_IMAGE_NAME)"

# Checks a running hn-web: make check-web WEB_URL=http://localhost:8081, plus ASK=--ask for one real /ask.
check-web:
	sh web/nginx/proxy_test.sh $(WEB_URL) $(ASK)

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
GAR_WEB_IMAGE = $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/$(DOCKER_REPO_NAME)/$(WEB_IMAGE_NAME)
SERVING_GCS_URI = gs://$(BUCKET_NAME)/serving
# One local job run peaked at 1.35 GB RSS (2026-12-04); about 3x headroom.
JOB_MEMORY ?= 4Gi
# /ask is public and each call spends OpenRouter credit; few instances bound how fast abuse can spend it.
API_MAX_INSTANCES ?= 2
ADC_FILE = $(HOME)/.config/gcloud/application_default_credentials.json

.PHONY: create-repo create-bucket create-secret upload-serving-data download-serving-data docker-run-gcs \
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

# Copy the job's files out of the bucket, e.g. before shutting the cloud project down.
# Goes to its own folder, so the local job's files in raw_data/serving/ are kept.
download-serving-data:
	mkdir -p raw_data/serving_cloud
	gcloud storage cp $(SERVING_GCS_URI)/stories.parquet $(SERVING_GCS_URI)/predictions.parquet \
		$(SERVING_GCS_URI)/embeddings.parquet raw_data/serving_cloud/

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

# ---- Web front-end on Cloud Run: its own image and service; never redeploys the API ----
.PHONY: build-web-cloud push-web deploy-web

build-web-cloud:
	docker build --platform linux/amd64 -t $(GAR_WEB_IMAGE):prod web/

push-web:
	docker push $(GAR_WEB_IMAGE):prod

# Looks up the API's URL (a read-only describe of $(CLOUD_RUN_SERVICE)), then deploys only $(WEB_SERVICE).
deploy-web:
	@api_url=$$(gcloud run services describe $(CLOUD_RUN_SERVICE) --region $(GCP_REGION) --format='value(status.url)'); \
	test -n "$$api_url" || { echo "could not read the URL of $(CLOUD_RUN_SERVICE)"; exit 1; }; \
	echo "deploying $(WEB_SERVICE), forwarding /api to $$api_url"; \
	gcloud run deploy $(WEB_SERVICE) --image $(GAR_WEB_IMAGE):prod \
		--region $(GCP_REGION) --allow-unauthenticated \
		--memory 256Mi --cpu 1 --max-instances 3 \
		--set-env-vars API_URL=$$api_url

# Local (Phase 1) targets. Cloud targets come in Phase 2.
IMAGE_NAME ?= hn-insights
KIND ?= lightgbm_extended

.PHONY: test score-new train card run-api build-docker-local docker-run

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
		-v "$(CURDIR)/raw_data/serving:/app/raw_data/serving:ro" "$(IMAGE_NAME)"

run-demo:
	uv run --with streamlit streamlit run demo/app.py

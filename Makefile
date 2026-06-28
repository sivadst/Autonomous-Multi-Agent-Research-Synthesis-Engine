.PHONY: test test-integration run setup

test:
	poetry run pytest app/tests

test-integration:
	docker-compose -f docker-compose.test.yml up -d
	sleep 2
	QDRANT_LOCATION=localhost:6334 ENVIRONMENT=test poetry run pytest app/tests
	docker-compose -f docker-compose.test.yml down

run:
	poetry run uvicorn app.api.main:app --reload

setup:
	poetry install

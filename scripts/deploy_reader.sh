#!/usr/bin/env bash
# Deploy the fine-tuned reader as its own Cloud Run service and point the app at it.
#
#   printf '%s' "$TINKER_API_KEY" | gcloud secrets create tinker-key --data-file=-      # once
#   READER_PATH=tinker://<run>/sampler_weights/<step> scripts/deploy_reader.sh
#
# Afterwards the app service gets MEMHIR_READER_URL=<reader url>; the dashboard's reader
# pill then says "connected" and "+ Memhir fine-tuned reader (open)" really re-reads lines.
set -euo pipefail
cd "$(dirname "$0")/.."
SERVICE=${SERVICE:-memhir-reader}
APP_SERVICE=${APP_SERVICE:-memhir-demo}
REGION=${REGION:-us-central1}
PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
[ -n "${READER_PATH:-}" ] || { echo "set READER_PATH=tinker://<run>/sampler_weights/<step>"; exit 1; }
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud secrets add-iam-policy-binding tinker-key --project "$PROJECT" \
  --member "serviceAccount:${RUNTIME_SA}" --role roles/secretmanager.secretAccessor --quiet >/dev/null

gcloud run deploy "$SERVICE" --project "$PROJECT" --source training --region "$REGION" \
  --allow-unauthenticated --min-instances 1 --max-instances 1 --cpu 1 --memory 2Gi --timeout 120 \
  --no-cpu-throttling \
  --set-secrets "TINKER_API_KEY=tinker-key:latest" \
  --set-env-vars "MEMHIR_READER_PATH=${READER_PATH}"

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')
echo "reader:   $URL   health: $(curl -s "$URL/health")"
gcloud run services update "$APP_SERVICE" --project "$PROJECT" --region "$REGION" --update-env-vars "MEMHIR_READER_URL=${URL}" >/dev/null
echo "app:      $APP_SERVICE now uses the reader (MEMHIR_READER_URL=$URL)"

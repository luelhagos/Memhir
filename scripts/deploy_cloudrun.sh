#!/usr/bin/env bash
# Deploy Memhir (browser / Home mode) to Google Cloud Run.
#
#   scripts/deploy_cloudrun.sh                       # uses the current gcloud project
#   PROJECT=my-project REGION=us-east1 scripts/deploy_cloudrun.sh
#   TEACHIFY_UI=1 SERVICE=memhir-demo MAX_INSTANCES=1 scripts/deploy_cloudrun.sh   # with the classroom alerts layer (teachify-ui branch)
# TEACHIFY_UI is only passed when set, so a Home-only deploy needs nothing new.
#
# One-time, before the first deploy (the key never goes into the image or the repo):
#   gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com
#   printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-key --data-file=-
#   # later key rotations:  printf '%s' "$NEW_KEY" | gcloud secrets versions add gemini-key --data-file=-
#
# Optional, the open fine-tuned reader on Tinker's endpoint (no sidecar):
#   printf '%s' "$TINKER_API_KEY" | gcloud secrets create tinker-key --data-file=-
#   TINKER_MODEL=tinker://<run>/sampler_weights/<step> ... scripts/deploy_cloudrun.sh
#
# The Cloud Run service account needs to read the secret; the script grants it.
set -euo pipefail
cd "$(dirname "$0")/.."

SERVICE=${SERVICE:-memhir}
REGION=${REGION:-us-east1}
PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
GEMINI_MODEL=${GEMINI_MODEL:-gemini-3.6-flash}
GEMINI_FALLBACK_MODEL=${GEMINI_FALLBACK_MODEL:-gemini-3.5-flash-lite}
[ -n "$PROJECT" ] || { echo "no gcloud project: set PROJECT=... or run gcloud config set project ..."; exit 1; }
# Optional: ACCESS_TOKEN (shell or .env; DEMO_TOKEN is the old name) is the class code every
# credit-spending call and teacher action needs. Unset, the service is open to anyone with the URL.
DEMO_TOKEN="${ACCESS_TOKEN:-${DEMO_TOKEN:-$(grep -E '^(ACCESS_TOKEN|DEMO_TOKEN)=' .env 2>/dev/null | head -1 | cut -d= -f2-)}}"
# --set-env-vars replaces the whole set, so keep the reader service's URL if that service exists.
READER_URL="${READER_URL:-$(gcloud run services describe "${READER_SERVICE:-memhir-reader}" --project "$PROJECT" --region "$REGION" --format 'value(status.url)' 2>/dev/null || true)}"

echo "project $PROJECT, region $REGION, service $SERVICE"
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud secrets add-iam-policy-binding gemini-key --project "$PROJECT" \
  --member "serviceAccount:${RUNTIME_SA}" --role roles/secretmanager.secretAccessor --quiet >/dev/null
[ -n "${TINKER_MODEL:-}" ] && gcloud secrets add-iam-policy-binding tinker-key --project "$PROJECT" \
  --member "serviceAccount:${RUNTIME_SA}" --role roles/secretmanager.secretAccessor --quiet >/dev/null

gcloud run deploy "$SERVICE" \
  --project "$PROJECT" \
  --source . \
  --region "$REGION" \
  --allow-unauthenticated \
  --min-instances 1 \
  --max-instances "${MAX_INSTANCES:-3}" \
  --cpu 1 \
  --memory 1Gi \
  --timeout 300 \
  --no-cpu-throttling \
  --set-secrets "GEMINI_API_KEY=gemini-key:latest${TINKER_MODEL:+,TINKER_API_KEY=tinker-key:latest}" \
  --set-env-vars "MEMHIR_SOURCE=browser,GEMINI_MODEL=${GEMINI_MODEL},GEMINI_FALLBACK_MODEL=${GEMINI_FALLBACK_MODEL}${TEACHIFY_UI:+,TEACHIFY_UI=${TEACHIFY_UI}}${DEMO_TOKEN:+,ACCESS_TOKEN=${DEMO_TOKEN}}${READER_URL:+,MEMHIR_READER_URL=${READER_URL}}${TINKER_MODEL:+,TINKER_MODEL=${TINKER_MODEL}}"

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')
echo
echo "deployed: $URL"
echo "health:   $(curl -s "$URL/health")"       # /healthz is swallowed by Cloud Run's front end; /health reaches the app
echo "phone:    open $URL on the phone (HTTPS, so the camera works without USB); laptop screen: $URL/?screen"
if [ -n "${DEMO_TOKEN:-}" ]; then echo "class code set. phones: $URL/?desk=1&token=$DEMO_TOKEN   teacher: $URL/teacher?token=$DEMO_TOKEN"; else echo "no class code: anyone with the URL can run checks (set ACCESS_TOKEN in .env to require one)"; fi
echo "note: /latest (the laptop screen) is per-instance state; with more than one instance the screen can"
echo "      miss checks. For a demo use --max-instances 1 (MAX_INSTANCES=1 re-run) or keep one phone at a time."

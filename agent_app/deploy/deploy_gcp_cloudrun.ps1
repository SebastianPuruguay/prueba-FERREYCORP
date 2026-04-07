param(
  [string]$EnvFile = ".\deploy\gcp_cloud_run.env"
)

if (-not (Test-Path $EnvFile)) {
  Write-Error "No se encontro el archivo de entorno: $EnvFile"
  exit 1
}

Get-Content $EnvFile | ForEach-Object {
  if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
  $name, $value = $_ -split '=', 2
  $name = $name.Trim()
  $value = $value.Trim()
  Set-Item -Path "Env:$name" -Value $value
}

$imageUri = "$env:GCP_REGION-docker.pkg.dev/$env:GCP_PROJECT_ID/$env:ARTIFACT_REPOSITORY/$env:IMAGE_NAME`:latest"

Write-Host "GCP_PROJECT_ID=$env:GCP_PROJECT_ID"
Write-Host "GCP_REGION=$env:GCP_REGION"
Write-Host "ARTIFACT_REPOSITORY=$env:ARTIFACT_REPOSITORY"
Write-Host "IMAGE_NAME=$env:IMAGE_NAME"
Write-Host "SERVICE_NAME=$env:SERVICE_NAME"
Write-Host "JOB_NAME=$env:JOB_NAME"
Write-Host "IMAGE_URI=$imageUri"

function Check-Exit($step) {
  if ($LASTEXITCODE -ne 0) {
    throw "Fallo en: $step (exit code $LASTEXITCODE)"
  }
}

Write-Host "`n==> Configurando proyecto"
gcloud config set project $env:GCP_PROJECT_ID
Check-Exit "gcloud config set project"

Write-Host "`n==> Creando repositorio Artifact Registry"
gcloud artifacts repositories create $env:ARTIFACT_REPOSITORY `
  --repository-format=docker `
  --location=$env:GCP_REGION `
  --description="Ferreycorp agent images"
if ($LASTEXITCODE -ne 0) {
  Write-Host "Aviso: el repositorio puede que ya exista o hubo otro problema."
}

Write-Host "`n==> Configurando autenticacion Docker"
gcloud auth configure-docker "$env:GCP_REGION-docker.pkg.dev" --quiet
Check-Exit "gcloud auth configure-docker"

Write-Host "`n==> Construyendo imagen"
docker build -t $imageUri .
Check-Exit "docker build"

Write-Host "`n==> Subiendo imagen"
docker push $imageUri
Check-Exit "docker push"

Write-Host "`n==> Desplegando servicio Cloud Run"
gcloud run deploy $env:SERVICE_NAME `
  --image $imageUri `
  --region $env:GCP_REGION `
  --platform managed `
  --allow-unauthenticated `
  --cpu $env:CPU `
  --memory $env:MEMORY `
  --timeout $env:TIMEOUT `
  --concurrency $env:CONCURRENCY `
  --min-instances $env:MIN_INSTANCES `
  --max-instances $env:MAX_INSTANCES `
  --set-env-vars "APP_ENV=production,AUTH_MODE=jwt,ALLOW_RULE_BASED_FALLBACK=false,DEMO_ACCESS_ENABLED=true,DEMO_ACCESS_ROLE=$env:DEMO_ACCESS_ROLE,DATABASE_URL=$env:DATABASE_URL,GCP_PROJECT_ID=$env:GCP_PROJECT_ID,GCS_BUCKET=$env:GCS_BUCKET,SCORED_DATA_URI=$env:SCORED_DATA_URI,MODEL_METRICS_URI=$env:MODEL_METRICS_URI,MODEL_ARTIFACT_URI=$env:MODEL_ARTIFACT_URI,THRESHOLD_URI=$env:THRESHOLD_URI,OPENAI_MODEL=$env:OPENAI_MODEL,MODEL_VERSION=$env:MODEL_VERSION,EXPORT_STORAGE_MODE=$env:EXPORT_STORAGE_MODE,EXPORTS_PREFIX=$env:EXPORTS_PREFIX" `
  --set-secrets "OPENAI_API_KEY=OPENAI_API_KEY:latest,JWT_SECRET=JWT_SECRET:latest,DEMO_ACCESS_CODE=DEMO_ACCESS_CODE:latest"
Check-Exit "gcloud run deploy"

Write-Host "`n==> Desplegando job Cloud Run"
gcloud run jobs deploy $env:JOB_NAME `
  --image $imageUri `
  --region $env:GCP_REGION `
  --command python `
  --args 05_load_agent_data.py `
  --cpu $env:CPU `
  --memory $env:MEMORY `
  --task-timeout "${env:TIMEOUT}s" `
  --set-env-vars "APP_ENV=production,AUTH_MODE=jwt,ALLOW_RULE_BASED_FALLBACK=false,DEMO_ACCESS_ENABLED=true,DEMO_ACCESS_ROLE=$env:DEMO_ACCESS_ROLE,DATABASE_URL=$env:DATABASE_URL,GCP_PROJECT_ID=$env:GCP_PROJECT_ID,GCS_BUCKET=$env:GCS_BUCKET,SCORED_DATA_URI=$env:SCORED_DATA_URI,MODEL_METRICS_URI=$env:MODEL_METRICS_URI,MODEL_ARTIFACT_URI=$env:MODEL_ARTIFACT_URI,THRESHOLD_URI=$env:THRESHOLD_URI,OPENAI_MODEL=$env:OPENAI_MODEL,MODEL_VERSION=$env:MODEL_VERSION,EXPORT_STORAGE_MODE=$env:EXPORT_STORAGE_MODE,EXPORTS_PREFIX=$env:EXPORTS_PREFIX" `
  --set-secrets "OPENAI_API_KEY=OPENAI_API_KEY:latest,JWT_SECRET=JWT_SECRET:latest,DEMO_ACCESS_CODE=DEMO_ACCESS_CODE:latest"
Check-Exit "gcloud run jobs deploy"

Write-Host "`nDespliegue completado."
Write-Host "Ejecuta la carga batch con:"
Write-Host "gcloud run jobs execute $env:JOB_NAME --region $env:GCP_REGION"
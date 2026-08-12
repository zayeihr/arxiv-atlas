<#
.SYNOPSIS
    Build, load, and (re)deploy agent-ms + its dashboard into the local minikube
    cluster.

.DESCRIPTION
    The k8s manifests use image tags `agent-ms:local` / `agent-ms-dashboard:local`
    with imagePullPolicy: IfNotPresent. Those `:local` tags are in no registry, so
    the images must be BUILT and then LOADED into the minikube node -- `minikube
    image load` only copies an already-built host image, it does not build. This
    script does the full sequence in order:

        1. docker build both images (repo root is the build context for both)
        2. kubectl apply -f k8s/   (configmap, secret, deployments, services, ingress)
        3. per service: scale to 0 -> remove stale minikube image -> load fresh
           -> scale back to 1 -> wait for Ready

    WHY the scale-to-0 dance in step 3 (this bit is load-bearing): `minikube image
    load <tag>` does NOT overwrite an image already cached under the same `:local`
    tag -- and `minikube image rm` REFUSES while a running pod references it. So a
    naive "build + load + rollout restart" silently keeps serving the OLD image:
    the new pod just relaunches stale code. Scaling the deployment to 0 first
    releases the tag, letting `image rm` + a fresh `image load` actually swap it in.

    NOTE: this deploys AGENT-MS only. topic-ms is a separate repo/pod -- the browse
    tab 404s until topic-ms is rebuilt+redeployed there too. See CLAUDE.md.

.PARAMETER DashboardOnly
    Skip the agent-ms API image; only rebuild/reload/restart the dashboard. Use
    this for fast dashboard-code iteration (the common case after a UI change).

.PARAMETER SkipBuild
    Skip docker build (just reload already-built images + re-apply). Rarely needed.

.EXAMPLE
    .\redeploy.ps1
    Full redeploy of agent-ms + dashboard.

.EXAMPLE
    .\redeploy.ps1 -DashboardOnly
    Rebuild + redeploy just the dashboard (e.g. after editing dashboard/app.py).
#>
[CmdletBinding()]
param(
    [switch]$DashboardOnly,
    [switch]$SkipBuild
)

# Stop on the first error; treat native-command failures as terminating too.
$ErrorActionPreference = "Stop"

# Always run from the repo root (this script's own directory), so the docker
# build contexts (`.`) and `-f` paths resolve no matter where it's invoked from.
Set-Location -Path $PSScriptRoot

function Invoke-Step {
    param([string]$Description, [scriptblock]$Action)
    Write-Host "==> $Description" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit $LASTEXITCODE): $Description"
    }
}

function Update-Service {
    <#
        Swap a freshly-built image into minikube for one deployment and bring it
        back up on the NEW image. The scale-to-0 dance is mandatory -- see the
        script header for why a plain `image load` + `rollout restart` silently
        keeps the old image.
    #>
    param([string]$Deployment, [string]$Image)

    # Release the tag: image rm won't work while a running pod references it.
    Invoke-Step "Scaling $Deployment to 0 (release image ref)" {
        kubectl scale "deployment/$Deployment" --replicas=0
    }
    # Best-effort wait for the pod to actually be gone (don't fail if already none).
    kubectl wait --for=delete pod -l "app=$Deployment" --timeout=60s 2>$null

    # Remove the stale cached image, then load the fresh one. `image rm` is
    # tolerant of "not present" (first-ever run) -- so don't let it abort here.
    Write-Host "==> Removing stale $Image from minikube (ok if absent)" -ForegroundColor Cyan
    minikube image rm $Image 2>$null

    Invoke-Step "Loading fresh $Image into minikube" {
        minikube image load $Image
    }

    Invoke-Step "Scaling $Deployment back to 1" {
        kubectl scale "deployment/$Deployment" --replicas=1
    }
    Invoke-Step "Waiting for $Deployment to be Ready" {
        kubectl rollout status "deployment/$Deployment" --timeout=120s
    }
}

# --- Pre-flight: the real Secret must exist and not be the placeholder --------
# Only relevant to the agent-ms API pod: it mounts agent-ms-secret via envFrom,
# and without a real Bedrock token every Bedrock-backed route (passes/heartbeat/
# approve) fails. The DASHBOARD pod uses no secret (only TOPIC_MS_URL/AGENT_MS_URL
# env), so -DashboardOnly skips this check entirely.
if (-not $DashboardOnly) {
    $secretPath = "k8s/secret.yaml"
    if (-not (Test-Path $secretPath)) {
        throw "Missing $secretPath. Create it with an AWS_BEARER_TOKEN_BEDROCK key (stringData, raw value) — or copy k8s/secret.example.yaml if you still have it locally; it is gitignored, so a fresh clone will not."
    }
    # Match only the actual token VALUE line, not the instructional comment
    # header (which legitimately mentions PASTE_HERE). Anchor on the key so a
    # populated secret whose header still explains the placeholder passes.
    if (Select-String -Path $secretPath -Pattern 'AWS_BEARER_TOKEN_BEDROCK:\s*"?PASTE_HERE' -Quiet) {
        throw "$secretPath still has the PASTE_HERE placeholder as its token value -- put the real Bedrock token in before deploying."
    }
}

# --- 1: build images ----------------------------------------------------------
if (-not $SkipBuild) {
    if (-not $DashboardOnly) {
        Invoke-Step "Building agent-ms:local" {
            docker build -t agent-ms:local -f Dockerfile .
        }
    }
    Invoke-Step "Building agent-ms-dashboard:local" {
        docker build -t agent-ms-dashboard:local -f dashboard/Dockerfile .
    }
}

# --- 2: apply manifests -------------------------------------------------------
# Idempotent: creates on first run, no-ops on unchanged objects afterward. Done
# BEFORE the image swaps so the deployments exist for Update-Service to scale.
Invoke-Step "Applying k8s manifests" {
    kubectl apply -f k8s/
}

# --- 3: swap in the fresh image(s) and bring pods back up ---------------------
# Update-Service does the scale-to-0 -> image rm -> image load -> scale-up dance
# that actually replaces the cached :local image (see the header for why a plain
# reload + restart does not).
if (-not $DashboardOnly) {
    Update-Service -Deployment "agent-ms" -Image "agent-ms:local"
}
Update-Service -Deployment "agent-ms-dashboard" -Image "agent-ms-dashboard:local"

Write-Host ""
Write-Host "Done. Open the dashboard with either:" -ForegroundColor Green
Write-Host "  kubectl port-forward svc/agent-ms-dashboard-service 8501:8501   # then http://localhost:8501"
Write-Host "  minikube tunnel                                                 # then http://localhost/  (ingress)"
Write-Host ""
Write-Host "Reminder: the Browse-taxonomy tab needs topic-ms's GET /v1/topics + " -ForegroundColor Yellow
Write-Host "/v1/topics/{id}/articles endpoints -- redeploy topic-ms in this same cluster too, or the tab 404s." -ForegroundColor Yellow

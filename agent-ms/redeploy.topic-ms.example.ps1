<#
.SYNOPSIS
    Build and (re)deploy topic-ms into the local minikube cluster.

    >>> THIS IS AN EXAMPLE FOR THE topic-ms REPO. <<<
    Copy it into the topic-ms repo root as `redeploy.ps1`, then confirm the two
    values in the param() block below match topic-ms's own k8s manifests before
    running. It was written from the agent-ms side, so the defaults are guesses.

.DESCRIPTION
    Same pattern (and same gotcha) as agent-ms's redeploy.ps1. topic-ms's k8s
    deployment uses a `:local` image tag with imagePullPolicy: IfNotPresent, which
    is in no registry -- so the image must be BUILT then LOADED into the minikube
    node. Steps:

        1. docker build the image (repo root is the build context)
        2. kubectl apply -f k8s/
        3. scale to 0 -> remove stale minikube image -> load fresh -> scale to 1
           -> wait for Ready

    WHY the scale-to-0 dance (load-bearing): `minikube image load <tag>` does NOT
    overwrite an image already cached under the same `:local` tag, and `minikube
    image rm` REFUSES while a running pod references it. So a naive "build + load
    + rollout restart" silently keeps serving the OLD image -- the new pod just
    relaunches stale code. Scaling to 0 first releases the tag so the swap sticks.
    (agent-ms hit exactly this: a rebuilt dashboard kept serving old code until
    the deployment was scaled to 0 before reloading.)

.PARAMETER SkipBuild
    Skip docker build (just reload the already-built image + re-apply).

.EXAMPLE
    .\redeploy.ps1
#>
[CmdletBinding()]
param(
    # >>> CONFIRM THESE TWO AGAINST topic-ms's k8s/deployment.yaml <<<
    #   $Deployment = metadata.name of the Deployment (what `kubectl` addresses).
    #   $Image      = the exact spec...image tag it runs. minikube image load and
    #                 rm must use this string EXACTLY or the swap silently no-ops.
    [string]$Deployment = "topic-ms",
    [string]$Image = "topic-ms:local",

    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Invoke-Step {
    param([string]$Description, [scriptblock]$Action)
    Write-Host "==> $Description" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit $LASTEXITCODE): $Description"
    }
}

# --- Pre-flight: real secret present? ----------------------------------------
# topic-ms mounts DB/Mongo + other creds via a Secret. Where a placeholder
# template exists locally (k8s/secret.example.yaml — gitignored, so not in a
# fresh clone), guard against deploying the placeholder value by accident.
# Adjust the key name to whatever topic-ms actually
# uses; delete this block if topic-ms has no secret. This mirrors the false
# positive agent-ms hit -- match the VALUE line, not the comment header that
# legitimately mentions the placeholder word.
$secretPath = "k8s/secret.yaml"
if (Test-Path $secretPath) {
    if (Select-String -Path $secretPath -Pattern ':\s*"?PASTE_HERE' -Quiet) {
        throw "$secretPath still has a PASTE_HERE placeholder as a value -- fill in the real creds before deploying."
    }
}

# --- 1: build -----------------------------------------------------------------
if (-not $SkipBuild) {
    Invoke-Step "Building $Image" {
        docker build -t $Image .
    }
}

# --- 2: apply manifests -------------------------------------------------------
Invoke-Step "Applying k8s manifests" {
    kubectl apply -f k8s/
}

# --- 3: swap in the fresh image and bring the pod back up ---------------------
Invoke-Step "Scaling $Deployment to 0 (release image ref)" {
    kubectl scale "deployment/$Deployment" --replicas=0
}
kubectl wait --for=delete pod -l "app=$Deployment" --timeout=60s 2>$null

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

Write-Host ""
Write-Host "Done. Smoke-test the new endpoints:" -ForegroundColor Green
Write-Host "  kubectl port-forward svc/topic-ms-service 8000:8000"
Write-Host "  # then, in another terminal:"
Write-Host "  Invoke-RestMethod http://localhost:8000/v1/topics | ConvertTo-Json -Depth 5"

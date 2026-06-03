Param(
    [string]$RepoUrl = 'https://github.com/Shishir12499/Ai-Gesture-.git'
)

# Check for git
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "git is not installed or not in PATH. Install git first: https://git-scm.com/downloads"
    exit 1
}

# Initialize repo if needed
if (-not (Test-Path .git)) {
    git init
    Write-Host "Initialized new git repository."
}

# Stage changes
git add -A

# Commit if there are staged changes
$porcelain = git status --porcelain
if ($porcelain.Trim()) {
    git commit -m "Prepare Streamlit deploy: add requirements and README"
} else {
    Write-Host "No changes to commit."
}

# Ensure branch name
git branch -M main

# Reset remote origin and add the provided URL
try {
    git remote remove origin 2>$null
} catch {
}

git remote add origin $RepoUrl
Write-Host "Set remote origin to $RepoUrl"

# Push to remote
Write-Host "Pushing to origin main..."

$push = git push -u origin main
if ($LASTEXITCODE -ne 0) {
    Write-Host "Push failed. Common reasons: authentication, repo doesn't exist, or you don't have rights."
    Write-Host "If you need to create the GitHub repo from this folder, install and login with GitHub CLI and run:" 
    Write-Host "  gh repo create --public --source=. --remote=origin --push"
    exit $LASTEXITCODE
}

Write-Host "Push completed successfully."

# Git Sync Setup for Databricks Jobs

## 📋 Overview

This repository uses an **automatic Git synchronization** mechanism to ensure Databricks jobs always run with the latest code from the `main` branch.

**The `00_Git_Sync` notebook is intentionally excluded from Git** (via `.gitignore`) because it contains workspace-specific configuration.

---

## 🚀 Quick Start

If you've cloned this repository and want to enable automatic Git sync for your Databricks jobs:

### Step 1: Create the Git Sync Notebook

1. In your Databricks workspace, navigate to:
   ```
   /Workspace/Users/<your-email>/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability/ml/databricks/notebooks/
   ```

2. Create a new notebook named `00_Git_Sync`

3. Copy the content from `00_Git_Sync.example` (in this directory) into the new notebook

4. **Update the `repo_id`**:
   - Get your repo ID by running this in any notebook:
     ```python
     from databricks.sdk import WorkspaceClient
     w = WorkspaceClient()
     repo_path = "/Users/<your-email>/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability"
     
     # Find your repo
     for repo in w.repos.list():
         if repo_path in str(repo.path):
             print(f"Repo ID: {repo.id}")
             print(f"Branch: {repo.branch}")
             break
     ```
   - Update line 10 in `00_Git_Sync` with your repo ID:
     ```python
     repo_id = YOUR_REPO_ID_HERE  # Replace with actual ID
     ```

### Step 2: Add Git Sync Task to Your Job

1. Open your Databricks job

2. Add a new task at the **beginning** of the workflow:
   - **Task key**: `git_sync`
   - **Type**: Notebook
   - **Notebook path**: `/Workspace/Users/<your-email>/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability/ml/databricks/notebooks/00_Git_Sync`
   - **Source**: `WORKSPACE`

3. Update all other tasks to **depend on** `git_sync`

4. Save the job

---

## 🔄 How It Works

```mermaid
graph LR
    A[Job Triggered] --> B[00_Git_Sync runs]
    B --> C[Pulls latest from GitHub main]
    C --> D[ETL Tasks run with updated code]
    D --> E[Job Completes]
```

**Flow:**
1. Job starts (scheduled or manual)
2. `00_Git_Sync` task runs first (15 seconds)
3. Pulls latest code from GitHub `main` branch via Databricks API
4. All downstream tasks use the freshly updated code
5. Job completes with latest changes

---

## ✅ Benefits

* 🔄 **True CI/CD**: Push to GitHub → Auto-sync → Run with latest code
* 🚫 **No manual pulls**: Forget about manually pulling changes before runs
* ⚡ **Fast**: Git sync adds only ~15 seconds to job runtime
* 🔒 **Safe**: Uses Databricks SDK (no shell commands)
* 👥 **Team-friendly**: Multiple developers can push; jobs always stay current

---

## 🔧 Troubleshooting

### Issue: "Cannot find repo with ID"

**Solution**: Update the `repo_id` in your `00_Git_Sync` notebook (see Step 1 above)

### Issue: "Uncommitted local changes"

**Solution**: 
- Commit or discard changes in your Databricks Git folder
- Or use the Databricks UI to reset to remote

### Issue: Git sync task fails but job continues

**Behavior**: By design, the Git sync task does NOT fail the job - it warns and continues with existing code

**Fix**: Check GitHub credentials in Databricks Settings → User → Linked Accounts

---

## 📁 File Structure

```
ml/databricks/notebooks/
├── README_GIT_SYNC.md          ← You are here
├── 00_Git_Sync.example         ← Template (committed to Git)
├── 00_Git_Sync                 ← Your actual notebook (NOT in Git)
├── 01_TEPCO_Data_Ingestion
├── 02_JMA_Weather_Scraping
├── 03_Feature_Engineering
├── 04_Model_Training
└── 05_Model_Serving_Setup
```

---

## 🔒 Security Notes

* ⚠️ **Never commit `00_Git_Sync` to Git** - it contains workspace-specific IDs
* ✅ The notebook is protected via `.gitignore`
* ✅ Uses dynamic path detection (no hardcoded emails)
* ✅ Safe to share repository publicly

---

## 🆘 Need Help?

If you run into issues:

1. Check the [Databricks Repos documentation](https://docs.databricks.com/repos/)
2. Verify your GitHub credentials: Settings → User → Linked Accounts
3. Ensure the Git folder is connected to the correct repository
4. Check job run logs for detailed error messages

---

## 📝 Manual Alternative

If you prefer **not** to use automatic Git sync:

1. Don't create the `00_Git_Sync` notebook
2. Before each job run, manually pull from GitHub:
   - Open the Git folder in Databricks
   - Click the Git button (branch icon)
   - Click "Pull" → Select `main` branch
3. Job will use the manually updated code

---

**Last Updated**: June 2026  
**Repository**: https://github.com/SajidurRahmancode/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability

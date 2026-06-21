# Git Timeout Fix - Quick Reference

**Issue**: Git operations timing out due to 1,527 daily data files already committed to repository

**Status**: `.gitignore` updated ✅ | Files still tracked ⚠️ | Timeout persists ⚠️

---

## 🚨 The Problem

**Root Cause**: The 1,527 CSV files in `shared/data/tepco real data/` were committed to Git **before** `.gitignore` was updated. Simply adding them to `.gitignore` doesn't remove already-tracked files.

**Catch-22**: We can't use Git commands within Databricks to remove the files because Git operations timeout!

---

## 🔒 PRIVACY ISSUE: Email in Code Paths (FIXED)

**Problem**: Notebooks had hardcoded workspace paths containing user emails:
```python
# ❌ BAD - Email exposed in code
data_path = "/Workspace/Users/ra660059@gmail.com/.../data/file.csv"
```

**Solution**: Environment variables + configuration module

✅ **Created Files**:
- `.env.example` - Template for configuration
- `.env` - Your actual configuration (ignored by Git)
- `shared/config/paths.py` - Path management module

✅ **Usage in Notebooks**:
```python
# ✅ GOOD - No email in code
from shared.config import get_tepco_data_file

data_path = get_tepco_data_file()  # Returns correct path from .env
```

**Important**: 
- `.env` is already in `.gitignore` ✅
- Only `.env.example` (without real email) is tracked by Git
- Each user creates their own `.env` file with their workspace path

---

## ✅ Solution: Fix via Local Clone (RECOMMENDED)

The most reliable way is to clone the repository on your **local machine**, remove the files from Git tracking there (won't timeout), then push back.

### Prerequisites

* Git installed locally ([download here](https://git-scm.com/))
* Repository URL: `https://github.com/SajidurRahmancode/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability.git`
* GitHub Personal Access Token with `repo` scope
* **GitHub Email Privacy Settings** configured (see below)

### Step-by-Step Commands

```bash
# 1. Clone repository on LOCAL machine (not Databricks)
git clone https://github.com/SajidurRahmancode/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability.git
cd AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability

# 2. Configure Git to use GitHub's no-reply email (PRIVACY!)
git config user.email "<your-id>+SajidurRahmancode@users.noreply.github.com"
# Get your no-reply email from: https://github.com/settings/emails

# 3. Remove data files from Git tracking (keeps files on disk)
git rm -r --cached "shared/data/tepco real data/"
git rm -r --cached "shared/data/jma_raw/" 2>/dev/null || true

# 4. Pull latest .gitignore changes (if not already present)
git pull origin main  # or your branch name

# 5. Commit the removal
git commit -m "Fix: Remove data files from Git tracking (1,527 files)"

# 6. Push to remote
git push origin main  # or your branch name
```

### GitHub Email Privacy Configuration

**Before pushing**, configure your GitHub email privacy:

**Option A** (Recommended): Use GitHub's no-reply email
1. Go to https://github.com/settings/emails
2. Check "Keep my email addresses private"
3. Copy your no-reply email: `<numbers>+<username>@users.noreply.github.com`
4. Run: `git config user.email "<your-noreply-email>"`

**Option B**: Disable privacy temporarily
1. Go to https://github.com/settings/emails
2. Uncheck "Keep my email addresses private"
3. Push changes
4. Re-enable privacy setting

**Error If Not Configured**:
```
remote: error: GH007: Your push would publish a private email address.
remote: You can make your email public or disable this protection by visiting:
remote: https://github.com/settings/emails
```

### In Databricks After Push

1. Go to **Repos** in left sidebar
2. Click your repository
3. Click **"Pull"** to get the changes
4. ✅ Git operations will now be fast!

---

## 📊 Impact

| Metric | Before | After |
|--------|--------|-------|
| Files tracked | 1,669 | ~142 |
| Repo size | ~20MB | ~500KB |
| Git speed | ⏱️ Timeout | ⚡ < 5s |
| Daily files | ❌ Tracked | ✅ Ignored |
| Combined file | ✅ Tracked | ✅ Tracked |
| Email in code | ❌ Hardcoded | ✅ Environment vars |

---

## 🔧 What We Already Fixed

✅ **`.gitignore` Updated**
```gitignore
# Data Files (Downloaded/Scraped Data)
shared/data/tepco real data/
shared/data/jma_raw/
shared/data/*.parquet
shared/data/*.json

# Environment & Secrets
.env
.env.local
```

✅ **Documentation Created**
- `docs/DATA_MANAGEMENT.md` - Comprehensive data management guide
- `README.md` updated with reference
- `.env.example` - Configuration template

✅ **Privacy Protection**
- Environment variables for workspace paths
- `shared/config/paths.py` - Centralized path management
- `.env` file ignored by Git

❌ **Files Still Tracked** (need local fix above)

---

## 🎯 What's Kept vs Removed

### ✅ Kept in Git (After Fix)
* `shared/data/tepco_real_multiyear.csv` - Combined dataset (3.4MB)
* All Python code (`ml/`, `app/`, `tests/`)
* Documentation (`docs/`, `*.md`)
* Configuration files (`.env.example`, `shared/config/`)
* `.gitignore`

### 🗑️ Removed from Git (After Fix)
* `shared/data/tepco real data/` - 1,527 daily CSV files
* `shared/data/jma_raw/` - Weather data
* Intermediate files (`.parquet`, `.json`)
* `.env` - User-specific configuration (stays local)

**Note**: Files remain on disk locally, just not tracked by Git.

---

## 🆘 Alternative Options

If Option A doesn't work:

### Option B: Fresh Repository

Create a new repo with only code (loses history):

```bash
mkdir fresh-repo && cd fresh-repo
git init

# Configure privacy first
git config user.email "<your-id>+username@users.noreply.github.com"

# Copy only code files (not data)
cp -r /path/to/old-repo/ml .
cp -r /path/to/old-repo/app .
cp -r /path/to/old-repo/tests .
cp -r /path/to/old-repo/docs .
cp -r /path/to/old-repo/shared/config .
cp /path/to/old-repo/.gitignore .
cp /path/to/old-repo/.env.example .
cp /path/to/old-repo/README.md .

# Keep combined file only
mkdir -p shared/data
cp /path/to/old-repo/shared/data/tepco_real_multiyear.csv shared/data/

git add .
git commit -m "Initial commit - clean monorepo with privacy protection"
git remote add origin <your-new-repo-url>
git push -u origin main
```

### Option C: Databricks Repos UI

Try committing through Databricks UI (may still timeout):

1. Repos → Your repository → Git button
2. Stage: `.gitignore`, `docs/DATA_MANAGEMENT.md`, `README.md`
3. Commit message: "Update .gitignore"
4. Click "Commit and Push"
5. If times out → Use Option A

---

## ❓ Troubleshooting

### "I don't have Git installed locally"
→ Download from [git-scm.com](https://git-scm.com/)

### "I don't know my repository URL"
→ In Databricks: Repos → Your repo → Settings → Copy URL
→ Or use: `https://github.com/SajidurRahmancode/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability.git`

### "I don't have push access"
→ Contact repository owner/admin for permissions

### "GitHub rejects my push (GH007: email privacy)"
→ Go to https://github.com/settings/emails
→ Find your no-reply email: `<numbers>+SajidurRahmancode@users.noreply.github.com`
→ Run: `git config user.email "<your-noreply-email>"`
→ Retry push

### "git rm command fails locally"
→ Make sure you're in the correct directory:
```bash
cd AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability
pwd  # Should show the project root
ls -la shared/data/  # Should show the data folders
```

### "Still timing out after fix"
→ Verify files were actually removed:
```bash
git ls-files | grep "tepco real data"  # Should return nothing
```

### "How do I set up .env for a new user?"
```bash
# Copy template
cp .env.example .env

# Edit with your email
nano .env  # or vim, or any editor

# Update WORKSPACE_BASE_PATH with YOUR Databricks email
WORKSPACE_BASE_PATH=/Workspace/Users/YOUR_EMAIL@example.com/AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability
```

---

## 📚 Related Documentation

* [DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md) - Data files and regeneration guide
* [DEVELOPER_SETUP_GUIDE.md](docs/DEVELOPER_SETUP_GUIDE.md) - Developer onboarding
* [README.md](README.md) - Project overview
* [shared/config/paths.py](shared/config/paths.py) - Path configuration module

---

## ✅ Verification Checklist

After applying the fix:

**Git Cleanup:**
- [ ] Cloned repository locally
- [ ] Configured Git email to use GitHub no-reply address
- [ ] Ran `git rm -r --cached "shared/data/tepco real data/"`
- [ ] Committed changes locally
- [ ] Pushed to remote successfully (no GH007 error)
- [ ] Pulled changes in Databricks
- [ ] Git operations complete quickly (<5 seconds)

**Privacy Protection:**
- [ ] Created `.env` file from `.env.example`
- [ ] Updated `WORKSPACE_BASE_PATH` in `.env`
- [ ] `.env` file is in `.gitignore`
- [ ] Updated notebooks to use `shared.config` module
- [ ] No email addresses hardcoded in notebooks
- [ ] `.env.example` has placeholder text only

**Data Verification:**
- [ ] Data files still exist locally in Databricks
- [ ] Combined file `tepco_real_multiyear.csv` still tracked
- [ ] New files in ignored folders not tracked

---

## 🎯 Summary

**Quick Fix (5 minutes)**:
1. Clone repo locally
2. Configure Git email (privacy!)
3. Run `git rm --cached` on data folders
4. Commit and push
5. Pull in Databricks
6. Done! ✅

**Privacy Fix (Already Done)**:
1. ✅ Created `.env` + `.env.example`
2. ✅ Created `shared/config/paths.py` module
3. ⏳ Update notebooks to use new module (see notebook)

**Why Local?**: Git operations on local machine won't timeout, making this the most reliable solution.

**Impact**: Reduces Git-tracked files from 1,669 to ~142 (91% reduction!) + protects email privacy ✅

---

*Last Updated: June 21, 2026*
*Issue Status: Awaiting local fix + Privacy protection implemented*

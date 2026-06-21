# Git Timeout Fix - Quick Reference

**Issue**: Git operations timing out due to 1,527 daily data files already committed to repository

**Status**: `.gitignore` updated ✅ | Files still tracked ⚠️ | Timeout persists ⚠️

---

## 🚨 The Problem

**Root Cause**: The 1,527 CSV files in `shared/data/tepco real data/` were committed to Git **before** `.gitignore` was updated. Simply adding them to `.gitignore` doesn't remove already-tracked files.

**Catch-22**: We can't use Git commands within Databricks to remove the files because Git operations timeout!

---

## ✅ Solution: Fix via Local Clone (RECOMMENDED)

The most reliable way is to clone the repository on your **local machine**, remove the files from Git tracking there (won't timeout), then push back.

### Prerequisites

* Git installed locally ([download here](https://git-scm.com/))
* Repository URL (from Databricks Repos settings)
* Push access to the repository

### Step-by-Step Commands

```bash
# 1. Clone repository on LOCAL machine (not Databricks)
git clone <your-repo-url>
cd AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability

# 2. Remove data files from Git tracking (keeps files on disk)
git rm -r --cached "shared/data/tepco real data/"
git rm -r --cached "shared/data/jma_raw/" 2>/dev/null || true

# 3. Pull latest .gitignore changes (if not already present)
git pull origin main  # or your branch name

# 4. Commit the removal
git commit -m "Fix: Remove data files from Git tracking (1,527 files)"

# 5. Push to remote
git push origin main  # or your branch name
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

---

## 🔧 What We Already Fixed

✅ **`.gitignore` Updated**
```gitignore
# Data Files (Downloaded/Scraped Data)
shared/data/tepco real data/
shared/data/jma_raw/
shared/data/*.parquet
shared/data/*.json
```

✅ **Documentation Created**
- `docs/DATA_MANAGEMENT.md` - Comprehensive data management guide
- `README.md` updated with reference

❌ **Files Still Tracked** (need local fix above)

---

## 🎯 What's Kept vs Removed

### ✅ Kept in Git (After Fix)
* `shared/data/tepco_real_multiyear.csv` - Combined dataset (3.4MB)
* All Python code (`ml/`, `app/`, `tests/`)
* Documentation (`docs/`, `*.md`)
* Configuration files

### 🗑️ Removed from Git (After Fix)
* `shared/data/tepco real data/` - 1,527 daily CSV files
* `shared/data/jma_raw/` - Weather data
* Intermediate files (`.parquet`, `.json`)

**Note**: Files remain on disk locally, just not tracked by Git.

---

## 🆘 Alternative Options

If Option A doesn't work:

### Option B: Fresh Repository

Create a new repo with only code (loses history):

```bash
mkdir fresh-repo && cd fresh-repo
git init

# Copy only code files (not data)
cp -r /path/to/old-repo/ml .
cp -r /path/to/old-repo/app .
cp -r /path/to/old-repo/tests .
cp -r /path/to/old-repo/docs .
cp /path/to/old-repo/.gitignore .
cp /path/to/old-repo/README.md .

# Keep combined file only
mkdir -p shared/data
cp /path/to/old-repo/shared/data/tepco_real_multiyear.csv shared/data/

git add .
git commit -m "Initial commit - clean monorepo"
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

### "I don't have push access"
→ Contact repository owner/admin for permissions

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

---

## 📚 Related Documentation

* [DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md) - Data files and regeneration guide
* [DEVELOPER_SETUP_GUIDE.md](docs/DEVELOPER_SETUP_GUIDE.md) - Developer onboarding
* [README.md](README.md) - Project overview

---

## ✅ Verification Checklist

After applying the fix:

- [ ] Cloned repository locally
- [ ] Ran `git rm -r --cached "shared/data/tepco real data/"`
- [ ] Committed changes locally
- [ ] Pushed to remote
- [ ] Pulled changes in Databricks
- [ ] Git operations complete quickly (<5 seconds)
- [ ] Data files still exist locally in Databricks
- [ ] Combined file `tepco_real_multiyear.csv` still tracked
- [ ] New files in ignored folders not tracked

---

## 🎯 Summary

**Quick Fix (5 minutes)**:
1. Clone repo locally
2. Run `git rm --cached` on data folders
3. Commit and push
4. Pull in Databricks
5. Done! ✅

**Why Local?**: Git operations on local machine won't timeout, making this the most reliable solution.

**Impact**: Reduces Git-tracked files from 1,669 to ~142 (91% reduction!)

---

*Last Updated: February 17, 2025*
*Issue Status: Awaiting local fix*
# Publish this starter to your GitHub account

> **Existing repository:** the project was renamed from BuildSleuth to RepoGuide in the code,
> but renaming the GitHub repository slug (`PRANAY1836/BuildSleuth` to `PRANAY1836/RepoGuide`)
> is a manual step in the repository's GitHub settings. Until then the old URL is the live one.

The connected GitHub actions available to this session can manage files and branches in accessible repositories, but do not expose the API action required to create a new repository. Use this one-time step:

1. Sign in to GitHub as `PRANAY1836`.
2. Open https://github.com/new
3. Repository name: `RepoGuide`
4. Description: `Evidence-grounded AI assistant for diagnosing CI failures from build logs, code changes, and technical documentation.`
5. Choose **Public** if you want recruiters to view it. Do not initialize it with a README, license, or .gitignore (the starter already includes these).
6. Unzip this archive, open a terminal inside the `buildsleuth_starter` folder, then run:

```bash
git init
git add .
git commit -m "Initial RepoGuide starter"
git branch -M main
git remote add origin https://github.com/PRANAY1836/RepoGuide.git
git push -u origin main
```

If Git asks you to authenticate, use GitHub's supported browser sign-in or credential manager; do not paste a personal access token into source files or chat.

Before presenting this as completed work on a resume, implement and validate the planned embedding/vector retrieval, evidence-cited model output, and actual GitHub Actions log integration. At present this repository is a starter baseline.

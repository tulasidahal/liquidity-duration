# Publishing checklist

Confirm author and employer rights over source, summary tables and supplement before publication. No license has been granted here. Consider BSD-3-Clause for original software once ownership is cleared. Record separate terms for summaries and text. Remove any uncleared content and revise affected checks before publishing. The market data are outside any proposed code license.

Extract a clean copy and run the README checks. Verify SHA256SUMS before changes. For a new repository with GitHub CLI and Git identity configured, use these commands in its root. Review the staged paths before committing. Regenerate the manifest after any authorized content changes.

```sh
sha256sum -c SHA256SUMS
gh auth login
gh auth status
git init -b main
git add .github .gitignore .gitattributes *.md CITATION.cff SHA256SUMS pyproject.toml requirements.txt docs examples reference src supplement tests
git diff --cached --stat
git commit -m "Release liquidity recovery algorithms and reproducibility checks"
gh repo create liquidity-duration-semimarkov --public --source=. --remote=origin --push --description "Semi-Markov liquidity recovery and sharp paired risk bounds for incomplete observations"
gh repo edit --add-topic semi-markov --add-topic partial-identification --add-topic mathematical-finance --add-topic reproducible-research
```

Confirm the remote tests pass. Connect the owner account to Zenodo, enable this repository and check the archive permissions before creating the release. Use the software title, ordered creators, affiliations, ORCIDs and version in CITATION.cff. Select Software, add the repository description, relevant topics and confirmed rights. Check the record preview. Use semantic version tags and confirm main points to the tested commit.

```sh
gh release create v1.0.0 --target main --title "Liquidity duration 1.0.0" --notes-file CHANGELOG.md
gh release view v1.0.0
```

Inspect the archived source and metadata. Verify the version DOI resolves to this release before adding it to the paper. Keep the concept DOI distinct. Publish corrections as new versions.

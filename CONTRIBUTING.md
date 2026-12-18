# Contributing to MolTrust-Bio

Start with the [README](README.md) for the prototype's scope and the [code of conduct](CODE_OF_CONDUCT.md) for how we work together.

## Choose a reporting route

For possible vulnerabilities or exposed credentials, use the [security policy](SECURITY.md). For public topics, search [existing issues](https://github.com/bahadoribehnoosh-debug/MolTrust-Bio/issues) first, then [choose a form](https://github.com/bahadoribehnoosh-debug/MolTrust-Bio/issues/new/choose).

| If you found… | Choose |
| --- | --- |
| An exception or unexpected software behaviour | Bug report |
| A discrepancy in the archived evidence or a repeat run | Reproducibility and evidence |
| A claim that needs qualification or a method that needs discussion | Scientific review |
| A missing capability | Feature request |
| Unclear instructions, a broken link or an incorrect citation | Documentation correction |
| A question or another topic | Custom issue |

Use small, public or synthetic examples. Remove credentials, private paths, identifying details and unpublished research from text, screenshots and attachments.

## Propose a change

1. Create a branch from `main` in your fork or in this repository if you have write access.
2. Keep the change focused. Link the relevant issue if one exists. For research claims, distinguish recorded observations from interpretations and cite the supporting evidence.
3. Follow the [README's review guidance](README.md#run-or-inspect). State which file you checked. The styled notebook is the execution entry point and the extracted modules are for review. Flag any differences that affect your change.
4. Open a pull request against `main`. Describe the checks you performed, their results and what remains untested.

## Check the relevant evidence

For documentation changes, preview the Markdown and check links. For changes affecting the evidence archive or its verifier, run the offline check from the repository root with Python 3.9 or later.

```sh
python tools/verify_evidence.py
```

Record the result and any discrepancy. Preserve the original pilot evidence when reporting a new run. File consistency alone does not establish scientific validity or independent provenance.

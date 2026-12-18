# MolTrust-Bio security policy

**Keep vulnerability details out of public issues, pull requests and notebook outputs.** This includes exposed credentials, unexpected access to private data, unsafe execution of downloaded content and suspected tampering with archived evidence.

## Report a concern

1. Open the [repository security page](https://github.com/bahadoribehnoosh-debug/MolTrust-Bio/security). If **Report a vulnerability** is available, use it to send a private report.
2. If that option is missing, use [Custom issue](https://github.com/bahadoribehnoosh-debug/MolTrust-Bio/issues/new?template=06-custom.yml) to ask only for a private contact. A suitable message is “How can I contact the maintainer privately about security?” Omit affected files, versions, impact, logs and attachments. Wait for a private route before sharing details.
3. If you exposed a credential, revoke or rotate it with the issuing service immediately. Deleting a public copy alone cannot invalidate it.

## What to share privately

- The affected commit or notebook revision and the component involved.
- What you observed, the conditions under which it happened and the possible impact.
- A minimal, redacted example using synthetic data, if safe to share.

Keep live secrets, personal information, restricted research data and complete session archives out of the report. Only test in environments you control. Coordinate any public disclosure with the maintainer so there is time to assess the impact and prepare a fix.

## Scope

MolTrust-Bio is a research prototype under active development. Please identify the exact revision you used, even for historical notebooks. The current `main` branch is the baseline for investigation. There is no published backport schedule.

An ordinary mismatch between a recorded result and a repeat run belongs in the [reproducibility form](https://github.com/bahadoribehnoosh-debug/MolTrust-Bio/issues/new?template=02-reproducibility.yml). If you suspect deliberate alteration or unauthorised access, report it privately first. A matching file hash alone cannot establish who created or approved an artefact.

# Signing Windows releases locally

Run from the repository root in 64-bit Windows PowerShell. Start with the
[release prerequisites](../RELEASING.md#build-and-validate-locally)
including the pinned Velopack CLI. The helper uses its bundled SignTool and
Azure plugin. There is no GitHub Actions signing workflow.

## Choose a build

| Build | Local settings present | No settings |
| --- | --- | --- |
| Development | Signed by default | Unsigned |
| Model download fixture | Signed app by default | Unsigned |
| Clean matching release tag, ordinary build | Signing required | Stops before contacting the release host |

For a local development build that uses no signing operations, run the
following on an untagged checkout. The same flag works with fixture options.

```powershell
.\build-release.ps1 -Unsigned
```

Look for `UNSIGNED` in PowerShell. Development and fixture builds are
ineligible for draft upload, even when signed. A failed signing request
stops the build. The builder never silently retries it as unsigned.

## Configure Azure Artifact Signing

1. Create a [Public Trust profile](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart#create-a-certificate-profile)
   under your validated identity. Review the subject preview. Anyone with a
   signed executable can inspect the publisher details, including the locality.
2. Verify the [Certificate Profile Signer role](https://learn.microsoft.com/en-us/azure/artifact-signing/tutorial-assign-roles)
   for the developer identity. Profile scope is sufficient.
3. If needed run `winget install --exact --id Microsoft.AzureCLI` and reopen
   PowerShell. Use the subscription and tenant of the signing account.

```powershell
$Tenant = Read-Host 'Azure tenant ID'
az login --tenant $Tenant
az account show --query "{User:user.name,Subscription:name,State:state}" -o table
.\.venv\Scripts\python.exe .\tools\setup_signing.py --check
```

In PowerShell, confirm the intended user and subscription, `Enabled`, the
CLI path and `Local probe compiled`. The check compiles a disposable
no-op executable without signing it. If you see `Azure CLI: not found`
after installation, restart the terminal application and rerun the check.
To enable signing, run the following.

```powershell
.\.venv\Scripts\python.exe .\tools\setup_signing.py
```

Enter the regional HTTPS endpoint, account name and profile name from the
portal. Check the summary in PowerShell. Type `SIGN` to request one real
signature on the probe. On a 403, check the endpoint region, tenant and
role. Look for `Valid timestamped signature.` and `Publisher subject:`.
Compare that identity with the Azure preview. Type `ENABLE` only if they
match. Any other answer leaves configuration unchanged.

After `Enabled`, confirm that both files are in the ignored `.signing/`
folder. The helper selects the CLI credential and saves no tokens.

- `artifact-signing.json` selects the Azure endpoint, account and profile.
- `signing.toml` contains `azure_trusted_sign_file` relative to this
  directory and `expected_signer`. The helper uses the exact certificate
  subject because Azure renews short-lived certificates.

For a separate SignTool configuration, set `sign_params` instead of the
Azure metadata key and provide the exact signer subject or thumbprint.
Include timestamping parameters. Use UTF-8 without a BOM. Keep credentials
out of command lines and source control. The helper refuses to overwrite
existing settings. Back up both files privately before changing profiles.
Check the publisher again after a profile change.

## Build and verify

```powershell
.\build-release.bat
$Receipt = Read-Host 'Full release-build.json path printed by the builder'
.\.venv\Scripts\python.exe .\tools\setup_signing.py --verify $Receipt
```

PowerShell should show `SIGNED` followed by two report paths and the receipt.
Expect five `Valid and timestamped` lines for Setup, `Voice Muffin.exe`,
`VoiceMuffin.exe`, `Update.exe` and `VoiceMuffinGPU.exe`, then `Verified`
with the expected version and publisher. This command checks the installer,
ZIP and full package against their receipt and verifies that the installer
embeds the full package. The decoder is signed before hashing. The other
four signatures are applied during packaging. Signing completed files
again would invalidate the recorded hashes.

Before signing, the builder checks the assembled files, release notes and
embedded project source against the disclosure rules. A failure names the
offending file. Correct the input, then rebuild. Legitimate copyright notices,
public certificate identities and ordinary build paths are allowed.
For a personal list of additional identifiers to reject, use the optional
ignored file `.signing/disclosure.toml`. Set `identifiers` to a nonempty
array of strings, such as the signing account name and private email.
Keep the list separate from the public repository. Without it, a public
checkout applies only the built-in path, signing material and source checks.

Only an approved, clean matching tag can proceed through the separate
[draft upload](../RELEASING.md#verify-and-upload-a-draft). The
publisher checks all five signatures again using the local expected identity.
A successful verification does not upload, install or publish anything.

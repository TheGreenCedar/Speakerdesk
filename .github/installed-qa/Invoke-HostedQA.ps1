# Run under 64-bit Windows PowerShell 5.1 on a disposable GitHub-hosted Windows job.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Candidate,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$ManifestSHA256,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$SourceCommit,
    [Parameter(Mandatory)][ValidateSet('0.8.4')][string]$Version,
    [Parameter(Mandatory)][string]$Proof
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -ne 'true' -or $env:SDQA_HOST_TYPE -ne 'github-hosted' -or
    $env:RUNNER_OS -ne 'Windows' -or $env:RUNNER_ARCH -ne 'X64' -or !$env:GITHUB_RUN_ID -or
    ![Environment]::Is64BitProcess -or $PSVersionTable.PSEdition -ne 'Desktop') {
    throw 'Requires Windows PowerShell in an ephemeral GitHub-hosted Windows x64 job.'
}
$admin = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (!$admin.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Cannot create disposable QA account.' }
if (Test-Path -LiteralPath $Proof) { throw 'Proof directory must be new.' }
$Proof = (New-Item -ItemType Directory -Path $Proof).FullName
$nonce = [guid]::NewGuid().ToString('N').Substring(0,12)
$name = 'sdqa' + $nonce
$stage = Join-Path $env:ProgramData ('SDQA-' + $nonce)
$stageCreated = $false
$account = $null
$proc = $null
$secret = $null
$status = [ordered]@{passed=$false; stage='input validation'; version=$Version; run=$env:GITHUB_RUN_ID
    attempt=$env:GITHUB_RUN_ATTEMPT; image=$env:ImageVersion; account_created=$false; account_removed=$false
    profile_removed=$false; stage_removed=$false; manifest_sha256=$ManifestSHA256; source_commit=$SourceCommit}
function Save-Status {
    [IO.File]::WriteAllText("$Proof\runner.json", ($status | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
}
function Read-ProfilePath {
    $key = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$($account.SID.Value)"
    if (Test-Path -LiteralPath $key) {
        $profileDir = (Get-ItemProperty -LiteralPath $key -Name ProfileImagePath).ProfileImagePath
        if ($profileDir -ne "$env:SystemDrive\Users\$name") { throw 'Unexpected account profile path.' }
        return $profileDir
    }
}
function Collect-Report {
    $profileDir = Read-ProfilePath
    if (!$profileDir) { return }
    $file = Join-Path $profileDir 'speakerdesk-observations.json'
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { return }
    $item = Get-Item -LiteralPath $file -Force
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.Length -gt 131072) {
        throw 'Unexpected child report.'
    }
    $bytes = [IO.File]::ReadAllBytes($file)
    $observed = [Text.Encoding]::UTF8.GetString($bytes) | ConvertFrom-Json
    [IO.File]::WriteAllBytes("$Proof\verification.json", $bytes)
    return $observed
}
try {
    $manifestPath = Join-Path $Candidate 'artifact-manifest.json'
    if ((Get-FileHash -LiteralPath $manifestPath).Hash -ne $ManifestSHA256) { throw 'Manifest digest mismatch.' }
    $m = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $exeName = "Speakerdesk_$($Version)_x64-setup.exe"
    $installer = Join-Path $Candidate $exeName
    if ($m.version -cne $Version -or $m.source_commit -cne $SourceCommit -or $m.platform -cne 'windows-x86_64' -or
        $m.source_dirty -isnot [bool] -or $m.source_dirty -or $m.authenticode_status -cne 'Valid' -or
        $m.signing.kind -cne 'azure-artifact-signing' -or $m.signing.payloads_observed_at_hook -ne $true -or
        $m.updater_signature.verified -ne $true -or $m.updater_signature.require_signed_version -ne $true -or
        $m.updater_signature.filename -cne $exeName -or !$m.updater_signature.signature -or
        $m.installer.name -cne $exeName -or $m.installer.bytes -ne (Get-Item -LiteralPath $installer).Length -or
        $m.installer.sha256 -ne (Get-FileHash -LiteralPath $installer).Hash -or
        ('fixture' -in $m.PSObject.Properties.Name) -or ('qualification_fixture' -in $m.PSObject.Properties.Name)) {
        throw 'Wrong release candidate.'
    }
    $status.stage = 'stage signed inputs'
    New-Item -ItemType Directory -Path $stage | Out-Null
    $stageCreated = $true
    Copy-Item -LiteralPath $manifestPath,$installer,"$PSScriptRoot\Observe-Install.ps1" -Destination $stage
    $status.stage = 'create disposable local user'
    Save-Status
    # The random logon secret exists in process memory only. No group additions,
    # policy changes, scheduled tasks, persistent passwords or remote sessions.
    $secret = [Security.SecureString]::new()
    $entropy = [byte[]]::new(40)
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($entropy)
        $alphabets = @('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz','0123456789','!#%+-=')
        for ($i=0; $i -lt $entropy.Length; $i++) {
            $alphabet = $alphabets[$i % 4]
            $secret.AppendChar($alphabet[$entropy[$i] % $alphabet.Length])
        }
        $secret.MakeReadOnly()
    } finally { $rng.Dispose(); [Array]::Clear($entropy,0,$entropy.Length) }
    $account = New-LocalUser -Name $name -Password $secret -AccountExpires (Get-Date).AddHours(1)
    $status.account_created = $true
    $status.stage = 'launch standard user'
    Save-Status
    # Use a new logon/profile. Leave ProcessStartInfo.EnvironmentVariables unset
    # so Windows builds the child environment for the new user.
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.UseShellExecute = $false
    $start.FileName = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $start.Arguments = '-NoLogo -NonInteractive -NoProfile -STA -ExecutionPolicy RemoteSigned -File "' +
        "$stage\Observe-Install.ps1" + '" -ExpectedSID ' + $account.SID.Value + ' -ManifestSHA256 ' + $ManifestSHA256
    $start.WorkingDirectory = $stage
    $start.Domain = $env:COMPUTERNAME
    $start.UserName = $name
    $start.LoadUserProfile = $true
    $start.Password = $secret
    $proc = [Diagnostics.Process]::Start($start)
    $secret.Dispose()
    $secret = $null
    $status.stage = 'standard user observation'
    Save-Status
    if (!$proc.WaitForExit(720000)) { throw 'Standard user observation exceeded 12 minutes.' }
    $status.child_exit = $proc.ExitCode
    $report = Collect-Report
    if (!$report -or $proc.ExitCode -ne 0 -or $report.passed -ne $true -or $report.standard_user -ne $true -or
        $report.artifact_manifest_sha256 -ne $ManifestSHA256 -or $report.installer_sha256 -ne $m.installer.sha256 -or
        $report.source_commit -cne $SourceCommit -or $report.version -cne $Version -or
        $report.app_driven_update_observed -ne $false) { throw 'Standard user observation did not pass.' }
    foreach ($phase in 'save','reopen','after reinstall') {
        $events = @($report.events | Where-Object { $_.action -ceq "$phase note readback" })
        if ($events.Count -ne 1 -or $events[0].observation.dictate_label -cne 'Dictate') {
            throw "Missing saved note evidence at $phase"
        }
    }
    $status.stage = 'verified'
} catch {
    $status.error_type = $_.Exception.GetType().Name
    $status.hresult = $_.Exception.HResult
    $status.script_line = $_.InvocationInfo.ScriptLineNumber
    $rootError = $_.Exception.GetBaseException()
    if ($rootError -is [ComponentModel.Win32Exception]) { $status.native_error = $rootError.NativeErrorCode }
} finally {
    if ($secret) { $secret.Dispose() }
    if ($account) {
        try {
            if ($proc -and !$proc.HasExited) { $proc.Kill(); [void]$proc.WaitForExit(5000) }
            if (!(Test-Path "$Proof\verification.json")) { [void](Collect-Report) }
        } catch { $status.collection_failed = $true }
        try {
            Remove-LocalUser -SID $account.SID
            $status.account_removed = !(Get-LocalUser | Where-Object { $_.SID -eq $account.SID })
        } catch { $status.removal_failed = $true }
        try {
            $profileDir = Read-ProfilePath
            if ($profileDir) {
                $query = "SID='$($account.SID.Value)'"
                $limit = (Get-Date).AddSeconds(25)
                do {
                    $local = Get-CimInstance Win32_UserProfile -Filter $query
                    if (!$local -or !$local.Loaded) { break }
                    Start-Sleep -Seconds 1
                } while ((Get-Date) -lt $limit)
                if ($local -and !$local.Loaded -and !$local.Special -and $local.LocalPath -eq $profileDir) {
                    Remove-CimInstance -InputObject $local
                }
            }
            $status.profile_removed = !(Read-ProfilePath) -and !(Test-Path "$env:SystemDrive\Users\$name")
        } catch { $status.profile_cleanup_failed = $true }
    }
    if ($stageCreated -and (Test-Path -LiteralPath $stage)) {
        try { Remove-Item -LiteralPath $stage -Recurse -Force } catch { $status.stage_cleanup_failed = $true }
    }
    $status.stage_removed = !(Test-Path -LiteralPath $stage)
    $status.passed = $status.stage -eq 'verified' -and $status.account_removed -and $status.profile_removed -and $status.stage_removed
    Save-Status
}
if (!$status.passed) { throw "Windows QA incomplete at $($status.stage). See runner.json and any child report." }
Write-Output "Signed $Version installer lifecycle passed. No app-driven update was attempted."

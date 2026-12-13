# Invoked only by Invoke-HostedQA.ps1 inside a fresh, disposable Windows user profile.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^S-1-5-21-(\d+-){3}\d+$')][string]$ExpectedSID,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$ManifestSHA256
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$profileDir = [Environment]::GetFolderPath('UserProfile')
$user = [Environment]::UserName
if ($identity.User.Value -ne $ExpectedSID -or $user -notmatch '^sdqa[a-f0-9]{12}$' -or
    $profileDir -ne "$env:SystemDrive\Users\$user" -or $PSScriptRoot -ne "$env:ProgramData\SDQA-$($user.Substring(4))") {
    throw 'Expected fresh QA identity and profile.'
}
$output = Join-Path $profileDir 'speakerdesk-observations.json'
if (Test-Path $output) { throw 'Refusing to overwrite observations.' }
$obs = [ordered]@{
    kind='signed-standard-user-install'; passed=$false; stage='identity'; standard_user=$false
    session_id=[Diagnostics.Process]::GetCurrentProcess().SessionId; authenticode_verified=$false
    save_reopen=$false; clean_shutdown=$false; uninstall_reinstall=$false; data_preserved=$false
    app_driven_update_observed=$false; capture_tested=$false; models_tested=$false
    artifact_manifest_sha256=$ManifestSHA256; events=@()
}
function Save-Observation([string]$Stage) {
    $obs.stage = $Stage
    [IO.File]::WriteAllText($output, ($obs | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))
}
function Record-Event([string]$Action,$Observation) {
    $obs.events += [ordered]@{at=[DateTime]::UtcNow.ToString('o'); action=$Action; observation=$Observation}
    Save-Observation $Action
}
function Get-Digest([string]$File) {
    $item = Get-Item -LiteralPath $File -Force
    if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Expected regular file.' }
    return (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLowerInvariant()
}
function Confirm-Trust([string]$File,[bool]$Owned) {
    $trust = Get-AuthenticodeSignature -LiteralPath $File
    if ($trust.Status -ne 'Valid') { throw 'Invalid Authenticode status.' }
    $publisher = $trust.SignerCertificate.Subject.Split(',')[0]
    if ($Owned) {
        if ($publisher -cne 'CN=Albert Najjar' -or !$trust.TimeStamperCertificate) { throw 'Wrong publisher or missing timestamp.' }
    } elseif ($publisher -cnotmatch '^CN=Microsoft (Corporation|Windows|Windows Publisher|Windows Software Compatibility Publisher)$') {
        throw 'Wrong Microsoft publisher.'
    }
    return @{status='Valid'; publisher=$publisher; timestamped=($null -ne $trust.TimeStamperCertificate)}
}
function Wait-Until([scriptblock]$Check,[int]$Seconds=30) {
    $end = [DateTime]::UtcNow.AddSeconds($Seconds)
    do {
        $value = & $Check
        if ($value) { return $value }
        Start-Sleep -Milliseconds 300
    } while ([DateTime]::UtcNow -lt $end)
    throw 'Timed out waiting for native evidence.'
}
function Confirm-Registration {
    if (Test-Path $machineKey) { throw 'Machine-wide registration unexpected.' }
    $reg = Get-ItemProperty -LiteralPath $userKey
    $dir = $reg.InstallLocation.Trim('"')
    if (!$dir.StartsWith("$env:LOCALAPPDATA\",[StringComparison]::OrdinalIgnoreCase) -or
        $dir -ne [IO.Path]::GetFullPath($dir) -or $reg.UninstallString.Trim('"') -ne "$dir\uninstall.exe" -or
        $reg.DisplayVersion -cne $m.version -or $reg.DisplayName -cne 'Speakerdesk' -or
        $reg.MainBinaryName -ine 'speakerdesk.exe' -or $reg.CurrentUser -ne '1' -or
        (Get-Item -LiteralPath 'HKCU:\Software\speakerdesk\Speakerdesk').GetValue('') -ne $dir) {
        throw 'Wrong registration, location or version.'
    }
    return $dir
}
function Install-Candidate([string]$Phase) {
    Save-Observation "$Phase installer"
    if ((Test-Path $userKey) -or (Test-Path $machineKey)) { throw 'Not a clean installation.' }
    if ((Get-Digest $setup) -cne $obs.installer_sha256) { throw 'Installer changed.' }
    $trust = Confirm-Trust $setup $true
    $proc = Start-Process -FilePath $setup -ArgumentList '/S','/CurrentUser','/NS' -PassThru
    if (!$proc.WaitForExit(150000) -or $proc.ExitCode -ne 0) { throw 'NSIS did not complete successfully.' }
    Save-Observation "$Phase registration"
    $dir = Confirm-Registration
    $inventory = [ordered]@{}
    $signatures = [ordered]@{}
    $owned = @('speakerdesk.exe','speakerdesk-capture.exe','speakerdesk_echo.dll','uninstall.exe')
    $items = @(Get-ChildItem -LiteralPath $dir -Recurse -Force)
    if (@($items | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count -gt 0) {
        throw 'Unexpected linked file under installation.'
    }
    $files = @($items | Where-Object { !$_.PSIsContainer })
    if ($files.Count -ne @($m.installed_payloads.PSObject.Properties).Count) { throw 'Unexpected installed file count.' }
    foreach ($file in $files) {
        $relative = $file.FullName.Substring($dir.Length + 1).Replace('\','/')
        Save-Observation "$Phase verify $relative"
        $hash = Get-Digest $file.FullName
        if ($relative -cnotin $m.installed_payloads.PSObject.Properties.Name -or
            $hash -cne $m.installed_payloads.$relative) { throw 'Installed bytes differ from manifest.' }
        $inventory[$relative] = $hash
        if ($file.Extension -in @('.exe','.dll')) {
            $signatures[$relative] = Confirm-Trust $file.FullName ($relative -in $owned)
        }
    }
    foreach ($required in $owned) {
        if (!$inventory.Contains($required)) { throw 'Missing owned signed file.' }
    }
    $cap = Get-Content -LiteralPath "$dir\speakerdesk-capture.exe.capability.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($cap.helper_sha256 -cne $inventory['speakerdesk-capture.exe']) { throw 'Wrong helper capability binding.' }
    Save-Observation "$Phase helper self-description"
    $desc = & "$dir\speakerdesk-capture.exe" --describe | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or $desc.type -cne 'helper_check' -or $desc.capture_started -ne $false -or
        $desc.capability_version -cne $cap.capability_version -or $desc.export_contract -cne $cap.export_contract -or
        $desc.progress_contract -cne $cap.progress_contract) { throw 'Installed helper self-description failed.' }
    Record-Event $Phase ([ordered]@{scope='HKCU'; location=$dir.Substring($env:LOCALAPPDATA.Length)
        version=$m.version; exit_code=$proc.ExitCode; installer=$trust; installed_payloads=$inventory
        signatures=$signatures; helper_describe_no_capture=$true})
    $obs.installed_payloads = $inventory
    $obs.authenticode_verified = $true
    return $dir
}
function Find-Control([string]$Text,[switch]$ByName,[switch]$Prefix) {
    Save-Observation "UI $Text"
    $root = [Windows.Automation.AutomationElement]::FromHandle($app.MainWindowHandle)
    $property = if ($ByName) { [Windows.Automation.AutomationElement]::NameProperty }
                else { [Windows.Automation.AutomationElement]::AutomationIdProperty }
    $scope = [Windows.Automation.TreeScope]::Descendants
    $condition = [Windows.Automation.PropertyCondition]::new($property,$Text)
    return Wait-Until {
        if ($app.HasExited) { throw 'Application exited unexpectedly.' }
        if ($Prefix) {
            $buttons = [Windows.Automation.PropertyCondition]::new(
                [Windows.Automation.AutomationElement]::ControlTypeProperty,[Windows.Automation.ControlType]::Button)
            foreach ($button in $root.FindAll($scope,$buttons)) {
                # A dialog closure can remove a button between discovery and name lookup.
                try { $label = [string]$button.Current.Name }
                catch [Windows.Automation.ElementNotAvailableException] { continue }
                if ($label -and $label.StartsWith($Text,[StringComparison]::Ordinal)) { return $button }
            }
        } else { return $root.FindFirst($scope,$condition) }
    }
}
function Invoke-Button($Control) {
    if (!$Control.Current.IsEnabled) { throw 'Control is disabled.' }
    # WebView2 exposes buttons with aria-expanded as expandable controls.
    $pattern = $null
    if ($Control.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern,[ref]$pattern)) {
        $pattern.Invoke()
    } elseif ($Control.TryGetCurrentPattern([Windows.Automation.ExpandCollapsePattern]::Pattern,[ref]$pattern)) {
        # aria-haspopup exposes Expand even when the button has no aria-expanded state.
        # The next check requires the actual popup and its enabled controls.
        $pattern.Expand()
    } else { throw "Unsupported action on $($Control.Current.AutomationId): $($Control.GetSupportedPatterns().ProgrammaticName -join ', ')" }
}
function Get-ValuePattern($Control) {
    return $Control.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern)
}
function Confirm-UI([string]$Phase,[switch]$Create) {
    Save-Observation "$Phase launch"
    if ((Confirm-Registration) -ne $directory -or (Get-Digest $exe) -cne $obs.installed_payloads['speakerdesk.exe']) {
        throw 'Running copy differs.'
    }
    $app = Start-Process -FilePath $exe -WorkingDirectory $directory -PassThru
    [void](Wait-Until {
        $app.Refresh()
        if ($app.HasExited) { throw 'Signed app exited at startup.' }
        return $app.MainWindowHandle -ne [IntPtr]::Zero
    } 60)
    if ($app.Path -ne $exe -or $app.SessionId -ne $obs.session_id) { throw 'Wrong application instance.' }
    $script:windowHandle = $app.MainWindowHandle
    Record-Event "$Phase launch" @{pid=$app.Id; window=$true}
    # Initial markup includes People before its handler is wired. On these fresh
    # profiles, setup first becomes visible after configuration and wiring.
    [void](Find-Control 'setup-card-install')
    Invoke-Button (Find-Control 'people-toggle')
    if ($Create) {
        (Get-ValuePattern (Find-Control 'person-name')).SetValue($person)
        Invoke-Button (Find-Control 'Add person' -ByName)
    }
    $saved = Get-ValuePattern (Find-Control "Saved name for $person" -ByName)
    if ($saved.Current.Value -cne $person) { throw 'Saved synthetic person did not match.' }
    Invoke-Button (Find-Control 'people-close')
    Record-Event "$Phase person readback" @{name=$person}
    if ($Create) {
        Invoke-Button (Find-Control 'setup-toggle')
        $voice = Find-Control 'recognize-voices'
        [void](Wait-Until { $voice.Current.IsEnabled })
        $toggle = $voice.GetCurrentPattern([Windows.Automation.TogglePattern]::Pattern)
        if ($toggle.Current.ToggleState -ne [Windows.Automation.ToggleState]::On) { throw 'Voice recognition did not default on.' }
        Invoke-Button (Find-Control 'model-details')
        $models = @('Speech detection','Speaker labels','Transcription','Automatic language',
            'Voice recognition','Overlapping voice separation','Three overlapping voices')
        foreach ($name in $models) { [void](Find-Control $name -ByName) }
        $root = [Windows.Automation.AutomationElement]::FromHandle($app.MainWindowHandle)
        $legacy = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Transcript timing')
        if ($root.FindFirst([Windows.Automation.TreeScope]::Descendants,$legacy)) { throw 'Legacy timing model is still shown.' }
        Invoke-Button (Find-Control 'settings-close')
        Record-Event 'initial model settings' @{visible=$models; voice_preference=$true}
    }
    Invoke-Button (Find-Control 'dictation-guide-open')
    $switch = Find-Control 'dictation-enable'
    [void](Wait-Until { $switch.Current.IsEnabled })
    $toggle = $switch.GetCurrentPattern([Windows.Automation.TogglePattern]::Pattern)
    $file = Join-Path $storage 'dictation-shortcut'
    if ($Create) {
        if ($toggle.Current.ToggleState -ne [Windows.Automation.ToggleState]::On) { throw 'Dictation did not default on.' }
        Record-Event 'initial shortcut enabled' @{enabled=$true}
        # The cloud desktop cannot focus the WebView2 checkbox. Exercise the
        # installed Edit menu and verify state independently in the app and on disk.
        Save-Observation 'UI Edit menu'
        Invoke-Button (Find-Control 'dictation-guide-close')
        Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class SpeakerdeskMenu {
    [DllImport("user32.dll")] static extern IntPtr GetMenu(IntPtr window);
    [DllImport("user32.dll")] static extern IntPtr GetSubMenu(IntPtr menu,int index);
    [DllImport("user32.dll")] static extern int GetMenuItemCount(IntPtr menu);
    [DllImport("user32.dll")] static extern uint GetMenuItemID(IntPtr menu,int index);
    [DllImport("user32.dll")] static extern uint GetMenuState(IntPtr menu,uint id,uint flags);
    [DllImport("user32.dll",CharSet=CharSet.Unicode)] static extern int GetMenuString(IntPtr menu,uint pos,StringBuilder name,int size,uint flags);
    [DllImport("user32.dll",CharSet=CharSet.Unicode)] static extern bool PostMessage(IntPtr window,uint msg,UIntPtr id,IntPtr param);
    public static string Activate(IntPtr window) {
        IntPtr menu=GetMenu(window);
        for(int i=0;i<GetMenuItemCount(menu);i++) {
            IntPtr sub=GetSubMenu(menu,i);
            for(int j=0;j<GetMenuItemCount(sub);j++) {
                var title=new StringBuilder(256);
                GetMenuString(sub,(uint)j,title,title.Capacity,0x400);
                string name=title.ToString().Replace("&","");
                if(!name.StartsWith("Dictate in Other Apps (hold Ctrl+Shift+Space)",StringComparison.Ordinal)) continue;
                uint id=GetMenuItemID(sub,j);
                if(id>65535 || (GetMenuState(sub,id,0)&11)!=8)
                    throw new Exception("Expected a checked, enabled dictation menu item.");
                if(!PostMessage(window,0x0111,new UIntPtr(id),IntPtr.Zero))
                    throw new Exception("Menu item could not be invoked.");
                return name;
            }
        }
        throw new Exception("Installed dictation menu item not found.");
    }
}
'@
        $item = [SpeakerdeskMenu]::Activate($app.MainWindowHandle)
        Record-Event 'shortcut menu selection' @{title=$item}
        [void](Wait-Until { Test-Path -LiteralPath $file })
        Invoke-Button (Find-Control 'dictation-guide-open')
        $switch = Find-Control 'dictation-enable'
        [void](Wait-Until { $switch.Current.IsEnabled })
        $toggle = $switch.GetCurrentPattern([Windows.Automation.TogglePattern]::Pattern)
    }
    Save-Observation 'UI shortcut opt-out'
    try {
        [void](Wait-Until {
            $switch.Current.IsEnabled -and $toggle.Current.ToggleState -eq [Windows.Automation.ToggleState]::Off -and
                (Test-Path -LiteralPath $file) -and [IO.File]::ReadAllText($file) -ceq ("off" + [char]10 + "Control+Shift+Space")
        })
    } catch {
        $fileExists = Test-Path -LiteralPath $file
        $obs.shortcut_readback = @{phase=$Phase; enabled=$switch.Current.IsEnabled; focused=$switch.Current.HasKeyboardFocus
            state=[string]$toggle.Current.ToggleState; file_present=$fileExists; title=$app.MainWindowTitle}
        if ($fileExists) { $obs.shortcut_readback.file_value = [IO.File]::ReadAllText($file) }
        throw
    }
    Invoke-Button (Find-Control 'dictation-guide-close')
    Record-Event "$Phase shortcut readback" @{enabled=$false; binding='Control+Shift+Space'}
    if ($m.version -eq '0.8.3') {
        if ($Create) {
            Invoke-Button (Find-Control 'new-note')
            (Get-ValuePattern (Find-Control 'note-text')).SetValue($note)
            [void](Find-Control $note -Prefix)
            Invoke-Button (Find-Control 'note-close')
        }
        Invoke-Button (Find-Control $note -Prefix)
        $text = Get-ValuePattern (Find-Control 'note-text')
        [void](Wait-Until { $text.Current.Value -ceq $note })
        $dictate = Find-Control 'note-dictate'
        if ($dictate.Current.Name -cne 'Dictate' -or !$dictate.Current.IsEnabled) {
            throw "Expected the Dictate button in the saved note. Found $($dictate.Current.Name)."
        }
        Record-Event "$Phase note readback" @{text=$note; dictate_label=$dictate.Current.Name}
    }
    Save-Observation "$Phase clean shutdown"
    $owned = @($app.Id)
    # Parent PIDs can outlive the original parent and be assigned to new processes.
    # Bind every level to creation times. Never discard an installed process.
    $processes = @(Get-CimInstance Win32_Process -Property Name,ProcessId,ParentProcessId,CreationDate,ExecutablePath)
    $birth = @{}
    foreach ($proc in $processes) { $birth[[string]$proc.ProcessId] = $proc.CreationDate }
    if (!$birth[[string]$app.Id]) { throw 'Could not identify the running app.' }
    $reused = @()
    do {
        $extra = @($processes | Where-Object {
            $_.ParentProcessId -in $owned -and $_.ProcessId -notin $owned -and $_.ProcessId -notin $reused
        })
        foreach ($descendant in $extra) {
            $parentBirth = $birth[[string]$descendant.ParentProcessId]
            if ($parentBirth -and $descendant.CreationDate -and $descendant.CreationDate -lt $parentBirth) {
                $reused += $descendant.ProcessId
            } else { $owned += $descendant.ProcessId }
        }
    } while ($extra.Count -gt 0)
    if (!$obs.Contains('process_checks')) { $obs.process_checks = @() }
    $obs.process_checks += [ordered]@{
        phase=$Phase; at=[DateTime]::UtcNow.ToString('o'); pid=$app.Id; remaining=@()
        members=@($processes | Where-Object { $_.ProcessId -in $owned -or $_.ProcessId -in $reused } | ForEach-Object {
            [ordered]@{pid=$_.ProcessId; parent=$_.ParentProcessId; name=$_.Name
                born=$_.CreationDate; parent_born=$birth[[string]$_.ParentProcessId]; predates_parent=($_.ProcessId -in $reused)}
        })
    }
    $tree = @($processes | Where-Object { $_.ProcessId -in $owned })
    if (!($tree | Where-Object { $_.ParentProcessId -eq $app.Id -and $_.ExecutablePath -eq $exe })) {
        throw 'Expected installed child host is missing.'
    }
    if (!$app.CloseMainWindow() -or !$app.WaitForExit(45000) -or $app.ExitCode -ne 0) { throw 'Normal shutdown failed.' }
    [void](Wait-Until {
        $running = Get-CimInstance Win32_Process -Property Name,ProcessId,ParentProcessId,CreationDate,ExecutablePath
        # Also include descendants created between the first snapshot and exit.
        # Keep following a recently exited parent unless its ID has been reused.
        $descendants = $obs.process_checks[-1].members
        $owned = @($descendants | Where-Object { !$_.predates_parent } | ForEach-Object { $_.pid })
        $liveBirth = @{}
        foreach ($p in $running) { $liveBirth[[string]$p.ProcessId] = $p.CreationDate }
        do {
            $added = $false
            foreach ($p in $running) {
                $parent = [string]$p.ParentProcessId
                if (!$birth[$parent] -or $p.ParentProcessId -notin $owned -or $p.ProcessId -in $owned) { continue }
                if (($liveBirth[$parent] -and $liveBirth[$parent] -ne $birth[$parent]) -or
                    ($p.CreationDate -and $p.CreationDate -lt $birth[$parent])) { continue }
                $owned += $p.ProcessId
                $birth[[string]$p.ProcessId] = $p.CreationDate
                $descendants += [ordered]@{pid=$p.ProcessId; parent=$p.ParentProcessId; name=$p.Name
                    born=$p.CreationDate; parent_born=$birth[$parent]; predates_parent=$false}
                $added = $true
            }
        } while ($added)
        $obs.process_checks[-1].members = $descendants
        $remaining = @()
        foreach ($p in $running) {
            $installed = $p.ExecutablePath -and $p.ExecutablePath.StartsWith("$directory\",[StringComparison]::OrdinalIgnoreCase)
            if ($installed -or ($p.ProcessId -in $owned -and $birth[[string]$p.ProcessId] -eq $p.CreationDate)) {
                $remaining += [ordered]@{pid=$p.ProcessId; parent=$p.ParentProcessId; name=$p.Name
                    born=$p.CreationDate; installed=[bool]$installed; at=[DateTime]::UtcNow.ToString('o')}
            }
        }
        $obs.process_checks[-1].remaining = $remaining
        return $remaining.Count -eq 0
    })
    Record-Event "$Phase shutdown" @{pid=$app.Id; exit_code=$app.ExitCode; owned_processes=@($obs.process_checks[-1].members | Where-Object { !$_.predates_parent }).Count; remaining=0}
}
try {
    Save-Observation 'profile isolation'
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) -or
        $env:USERPROFILE -ne $profileDir -or $env:APPDATA -ne "$profileDir\AppData\Roaming" -or
        $env:LOCALAPPDATA -ne "$profileDir\AppData\Local" -or $env:SPEAKERDESK_HOME -or $env:SPEAKERDESK_NATIVE_MODELS) {
        throw 'Not a fresh standard user environment.'
    }
    $obs.standard_user = $true
    $storage = "$env:APPDATA\com.speakerdesk.desktop"
    $database = "$storage\speakerdesk.sqlite"
    $userKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Speakerdesk'
    $machineKey = 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Speakerdesk'
    if ((Test-Path $storage) -or (Test-Path "$env:LOCALAPPDATA\com.speakerdesk.desktop")) { throw 'Expected fresh app profile.' }
    Save-Observation 'verify manifest'
    $manifest = "$PSScriptRoot\artifact-manifest.json"
    if ((Get-Digest $manifest) -ne $ManifestSHA256) { throw 'Manifest pin mismatch.' }
    $m = Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json
    $obs.source_commit = $m.source_commit
    $obs.version = $m.version
    $obs.installer_sha256 = $m.installer.sha256
    $setup = Join-Path $PSScriptRoot $m.installer.name
    $person = 'QA Person ' + $user.Substring(4)
    $note = 'QA Note ' + $user.Substring(4)
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    $directory = Install-Candidate 'initial'
    $exe = "$directory\speakerdesk.exe"
    Confirm-UI 'save' -Create
    Confirm-UI 'reopen'
    $obs.save_reopen = $true
    Save-Observation 'verify before uninstall'
    $before = Get-Digest $database
    $uninstall = "$directory\uninstall.exe"
    if ((Confirm-Registration) -ne $directory -or (Get-Digest $uninstall) -cne $obs.installed_payloads['uninstall.exe']) {
        throw 'Uninstaller identity changed.'
    }
    Save-Observation 'uninstall'
    $un = Start-Process -FilePath $uninstall -ArgumentList '/S' -PassThru
    if (!$un.WaitForExit(90000) -or $un.ExitCode -ne 0) { throw 'Uninstall failed.' }
    [void](Wait-Until {
        if ((Test-Path $userKey) -or (Test-Path $machineKey)) { return $false }
        foreach ($path in $obs.installed_payloads.Keys) {
            if (Test-Path -LiteralPath (Join-Path $directory $path)) { return $false }
        }
        return $true
    })
    $after = Get-Digest $database
    if ($after -cne $before) { throw 'Uninstall changed the database.' }
    Record-Event 'uninstalled' @{exit_code=$un.ExitCode; payloads_removed=$true; registration_removed=$true
        database_before=$before; database_after=$after}
    if ((Install-Candidate 'reinstall') -ne $directory) { throw 'Installation directory changed.' }
    $obs.uninstall_reinstall = $true
    Confirm-UI 'after reinstall'
    $obs.data_preserved = $true
    $obs.clean_shutdown = $true
    $obs.passed = $true
    Save-Observation 'complete'
} catch {
    $obs.error_type = $_.Exception.GetType().Name
    $obs.hresult = $_.Exception.HResult
    $obs.script_line = $_.InvocationInfo.ScriptLineNumber
    if ($obs.stage -like 'UI *') {
        $obs.problem = $_.Exception.Message
        try {
            $root = [Windows.Automation.AutomationElement]::FromHandle($script:windowHandle)
            $controls = $root.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
            $obs.visible_buttons = @($controls | Where-Object { $_.Current.ControlType -eq [Windows.Automation.ControlType]::Button } | ForEach-Object { $_.Current.Name })
        } catch { $obs.diagnostic_failed = $true }
    }
    $obs.passed = $false
    Save-Observation $obs.stage
    exit 1
}

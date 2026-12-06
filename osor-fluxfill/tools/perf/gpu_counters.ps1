param(
    [Parameter(Mandatory = $true)][int]$TargetPid,
    [Parameter(Mandatory = $true)][string]$Luid,
    [Parameter(Mandatory = $true)][string]$OutFile,
    [Parameter(Mandatory = $true)][string]$StopFile
)
# Samples the same Windows counters Task Manager uses, once per Get-Counter call
# (~1.3 s), re-expanding wildcards every call so new process instances are seen.
$paths = @(
    "\GPU Engine(*$Luid*)\Utilization Percentage",
    "\GPU Adapter Memory($Luid*)\Dedicated Usage",
    "\GPU Adapter Memory($Luid*)\Shared Usage",
    "\GPU Process Memory(pid_$($TargetPid)_*)\Dedicated Usage",
    "\GPU Process Memory(pid_$($TargetPid)_*)\Shared Usage"
)
$rx = '^pid_(\d+)_.*_eng_(\d+)_engtype_(.+)$'
$w = [System.IO.StreamWriter]::new($OutFile, $false, [System.Text.Encoding]::ASCII)
while (-not (Test-Path $StopFile)) {
    $s = Get-Counter -Counter $paths -ErrorAction SilentlyContinue
    if (-not $s) { continue }
    $t = ([DateTimeOffset]$s.Timestamp).ToUnixTimeMilliseconds() / 1000.0
    $engAll = @{}; $engProc = @{}
    $ded = 0; $sh = 0; $pded = 0; $psh = 0
    foreach ($c in $s.CounterSamples) {
        $p = $c.Path.ToLower()
        if ($p -like '*\utilization percentage') {
            if ($c.InstanceName -match $rx) {
                $key = $Matches[3] + '#' + $Matches[2]
                $engAll[$key] = ($engAll[$key] + $c.CookedValue)
                if ([int]$Matches[1] -eq $TargetPid) { $engProc[$key] = ($engProc[$key] + $c.CookedValue) }
            }
        } elseif ($p -like '*gpu adapter memory*dedicated usage') { $ded += $c.CookedValue }
        elseif ($p -like '*gpu adapter memory*shared usage') { $sh += $c.CookedValue }
        elseif ($p -like '*gpu process memory*dedicated usage') { $pded += $c.CookedValue }
        elseif ($p -like '*gpu process memory*shared usage') { $psh += $c.CookedValue }
    }
    # Task Manager graph per engine type = busiest engine of that type (sum over processes).
    $byType = @{}; $byTypeProc = @{}
    foreach ($k in $engAll.Keys) { $ty = $k.Split('#')[0]; $v = [math]::Min(100, $engAll[$k]); if (-not $byType.ContainsKey($ty) -or $v -gt $byType[$ty]) { $byType[$ty] = $v } }
    foreach ($k in $engProc.Keys) { $ty = $k.Split('#')[0]; $v = [math]::Min(100, $engProc[$k]); if (-not $byTypeProc.ContainsKey($ty) -or $v -gt $byTypeProc[$ty]) { $byTypeProc[$ty] = $v } }
    $rec = [ordered]@{ t = $t; eng = $byType; proc_eng = $byTypeProc;
        ded_mb = [math]::Round($ded / 1MB, 1); shared_mb = [math]::Round($sh / 1MB, 1);
        proc_ded_mb = [math]::Round($pded / 1MB, 1); proc_shared_mb = [math]::Round($psh / 1MB, 1) }
    $w.WriteLine(($rec | ConvertTo-Json -Compress -Depth 3))
    $w.Flush()
}
$w.Close()

param(
    [string]$ResultsRoot = (Join-Path $PSScriptRoot "results"),
    [string]$LogName = "SMOKE_AND_RESIDUAL_RUNS_LOG.md",
    [string[]]$ProtectedRuns = @("rubric-review-v1"),
    [int]$KeepWhenTaskCountExceeds = 20
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath $ResultsRoot).Path.TrimEnd('\')
$rootPrefix = $root + '\'
$logPath = Join-Path $root $LogName

function Get-RunSnapshot([System.IO.DirectoryInfo]$Directory) {
    $files = @(Get-ChildItem -LiteralPath $Directory.FullName -Recurse -File -ErrorAction SilentlyContinue)
    $taskIds = [System.Collections.Generic.HashSet[string]]::new()
    foreach ($file in $files) {
        foreach ($match in [regex]::Matches($file.FullName, 'Q\d{3}')) {
            [void]$taskIds.Add($match.Value)
        }
    }
    $manifest = $null
    $manifestPath = Join-Path $Directory.FullName "manifest.json"
    if (Test-Path -LiteralPath $manifestPath) {
        try { $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json } catch {}
    }
    $failureRows = @()
    $failurePath = Join-Path $Directory.FullName "failures.jsonl"
    if (Test-Path -LiteralPath $failurePath) {
        foreach ($line in Get-Content -LiteralPath $failurePath) {
            if (-not [string]::IsNullOrWhiteSpace($line)) {
                try { $failureRows += ($line | ConvertFrom-Json) } catch {
                    $failureRows += [pscustomobject]@{ stage = "unparsed"; task_id = ""; error = $line }
                }
            }
        }
    }
    $size = [long](($files | Measure-Object Length -Sum).Sum)
    $latestTicks = if ($files.Count) {
        [long](($files | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc.Ticks)
    } else { 0 }
    [pscustomobject]@{
        Directory = $Directory
        Files = $files
        TaskIds = @($taskIds | Sort-Object)
        Manifest = $manifest
        Failures = $failureRows
        SizeBytes = $size
        Signature = "$($files.Count)|$size|$latestTicks"
    }
}

function Count-Files($Files, [string]$Pattern) {
    return @($Files | Where-Object { $_.FullName -match $Pattern }).Count
}

$snapshots = @(
    Get-ChildItem -LiteralPath $root -Directory |
        Sort-Object Name |
        ForEach-Object { Get-RunSnapshot $_ }
)

$kept = @()
$candidates = @()
foreach ($snapshot in $snapshots) {
    $protected = $ProtectedRuns -contains $snapshot.Directory.Name
    $large = $snapshot.TaskIds.Count -gt $KeepWhenTaskCountExceeds
    if ($protected -or $large) { $kept += $snapshot } else { $candidates += $snapshot }
}

$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add("# 冒烟实验与残存结果整合记录")
$lines.Add("")
$lines.Add("- 生成时间：$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')")
$lines.Add("- 结果根目录：``$root``")
$lines.Add("- 保留规则：唯一任务数超过 $KeepWhenTaskCountExceeds，或属于明确保护的当前运行目录。")
$lines.Add("- 删除规则：其余冒烟、pilot及未完成残存目录在记录完成且删除前签名未变化时删除。")
$lines.Add("")
$lines.Add("## 保留的运行")
$lines.Add("")
$lines.Add("| 目录 | 唯一任务数 | 文件数 | 大小（MB） | 保留原因 |")
$lines.Add("|---|---:|---:|---:|---|")
foreach ($snapshot in $kept) {
    $reason = if ($ProtectedRuns -contains $snapshot.Directory.Name) { "当前运行，强制保护" } else { "运行超过20道任务" }
    $lines.Add("| $($snapshot.Directory.Name) | $($snapshot.TaskIds.Count) | $($snapshot.Files.Count) | $([math]::Round($snapshot.SizeBytes / 1MB, 2)) | $reason |")
}
$lines.Add("")
$lines.Add("## 待删除运行的完整记录")
$lines.Add("")

foreach ($snapshot in $candidates) {
    $name = $snapshot.Directory.Name
    $manifest = $snapshot.Manifest
    $manifestTaskCount = if ($null -ne $manifest -and $manifest.task_ids) { @($manifest.task_ids).Count } else { 0 }
    $lines.Add("### $name")
    $lines.Add("")
    $lines.Add("- 路径：``$($snapshot.Directory.FullName)``")
    $lines.Add("- 可识别唯一任务：$($snapshot.TaskIds.Count)；manifest声明任务：$manifestTaskCount")
    $lines.Add("- 文件：$($snapshot.Files.Count)；大小：$([math]::Round($snapshot.SizeBytes / 1MB, 2)) MB")
    $lines.Add("- 最后目录时间：$($snapshot.Directory.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'))")
    if ($null -ne $manifest) {
        $lines.Add("- 执行模型：$($manifest.executor_model)；Judge：$($manifest.judge_model)")
        $lines.Add("- 拓扑：$(@($manifest.topologies) -join ', ')；repeats：$($manifest.repeats)；rounds：$($manifest.rounds)")
        $lines.Add("- Rubric/Evaluation/Task策略：$($manifest.rubric_policy_version) / $($manifest.evaluation_policy_version) / $($manifest.task_requirement_policy_version)")
    }
    $lines.Add("- 资产计数：raw=$(Count-Files $snapshot.Files '\\raw\\')，rubrics=$(Count-Files $snapshot.Files '\\rubrics\\')，reviews=$(Count-Files $snapshot.Files '\\rubric_reviews\\')，evaluations=$(Count-Files $snapshot.Files '\\evaluations\\')，failures=$($snapshot.Failures.Count)")
    $lines.Add("")
    $lines.Add("#### 任务记录")
    $lines.Add("")
    if (-not $snapshot.TaskIds.Count) {
        $lines.Add("无可识别的Qxxx任务记录。")
    } else {
        $lines.Add("| 任务 | raw文件 | Rubric文件 | 审核文件 | Evaluation文件 | 失败记录 |")
        $lines.Add("|---|---:|---:|---:|---:|---:|")
        foreach ($taskId in $snapshot.TaskIds) {
            $taskFiles = @($snapshot.Files | Where-Object { $_.FullName -match [regex]::Escape($taskId) })
            $taskFailures = @($snapshot.Failures | Where-Object { [string]$_.task_id -eq $taskId }).Count
            $lines.Add("| $taskId | $(Count-Files $taskFiles '\\raw\\') | $(Count-Files $taskFiles '\\rubrics\\') | $(Count-Files $taskFiles '\\rubric_reviews\\') | $(Count-Files $taskFiles '\\evaluations\\') | $taskFailures |")
        }
    }
    if ($snapshot.Failures.Count) {
        $lines.Add("")
        $lines.Add("#### 失败摘要")
        $lines.Add("")
        foreach ($failure in $snapshot.Failures) {
            $errorText = ([string]$failure.error).Replace("`r", " ").Replace("`n", " ").Replace("|", "\|")
            $lines.Add("- $([string]$failure.task_id) / $([string]$failure.stage)：$errorText")
        }
    }
    $lines.Add("")
}

$lines.Add("## 删除执行结果")
$lines.Add("")
$lines.Add("本节在删除动作完成后追加。")
$lines.Add("")
[System.IO.File]::WriteAllLines($logPath, $lines, [System.Text.UTF8Encoding]::new($false))

$outcomes = [System.Collections.Generic.List[string]]::new()
foreach ($snapshot in $candidates) {
    $target = $snapshot.Directory.FullName
    $resolvedTarget = (Resolve-Path -LiteralPath $target).Path
    $parent = Split-Path -Parent $resolvedTarget
    if (-not $resolvedTarget.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or $parent -ne $root) {
        $outcomes.Add("- 跳过 ``$target``：目标路径未通过results直属子目录安全校验。")
        continue
    }
    $current = Get-RunSnapshot (Get-Item -LiteralPath $resolvedTarget)
    if ($current.Signature -ne $snapshot.Signature) {
        $outcomes.Add("- 跳过 ``$target``：清点后目录发生变化，可能仍有进程使用。")
        continue
    }
    Remove-Item -LiteralPath $resolvedTarget -Recurse -Force
    $outcomes.Add("- 已删除 ``$target``（任务数=$($snapshot.TaskIds.Count)，文件数=$($snapshot.Files.Count)，大小=$([math]::Round($snapshot.SizeBytes / 1MB, 2)) MB）。")
}
Add-Content -LiteralPath $logPath -Value $outcomes -Encoding utf8

Write-Output ([pscustomobject]@{
    Log = $logPath
    Kept = @($kept.Directory.Name)
    DeletedOrConsidered = @($candidates.Directory.Name)
    Outcomes = @($outcomes)
} | ConvertTo-Json -Depth 4)

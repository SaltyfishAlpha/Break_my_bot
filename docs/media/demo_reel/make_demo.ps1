# Builds the full demo video from the frames DemoReel.cs records (logs/demo/full/<segment>/f00000.png + captions.json):
# caption panels and title / section / end cards drawn with System.Drawing in the deck's style, then ffmpeg.
#   powershell -NoProfile -ExecutionPolicy Bypass -File docs\media\demo_reel\make_demo.ps1 [-Out docs\media\demo_full.mp4] [-Only intro,ice]
param(
    [string]$Root = (Join-Path $PSScriptRoot '..\..\..\logs\demo\full'),
    [string]$Out = (Join-Path $PSScriptRoot '..\demo_full.mp4'),
    [int]$Crf = 23,
    [string[]]$Only = @(),
    [switch]$CardsOnly
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$Root = [IO.Path]::GetFullPath($Root)
$Out = [IO.Path]::GetFullPath($Out)
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
$cards = Join-Path $Root '_cards'
$parts = Join-Path $Root '_parts'
New-Item -ItemType Directory -Force $cards, $parts | Out-Null
$W = 1920; $H = 1080; $FPS = 30

# --- palette and fonts (presentation/build_deck.ps1) --------------------------------------------------------------
function Col([string]$hex, [int]$a = 255) {
    [System.Drawing.Color]::FromArgb($a, [Convert]::ToInt32($hex.Substring(0, 2), 16), [Convert]::ToInt32($hex.Substring(2, 2), 16), [Convert]::ToInt32($hex.Substring(4, 2), 16))
}
$INK = '1C2127'; $CYAN = '4FC3F7'; $CYANDK = '1F9BCF'; $MUTED = 'A9B4BF'; $SOFT = 'D5DBE1'
$px = [System.Drawing.GraphicsUnit]::Pixel
function F([string]$family, [float]$size) { New-Object System.Drawing.Font($family, $size, [System.Drawing.FontStyle]::Regular, $px) }
$HEAD = 'Bahnschrift SemiBold'; $BODY = 'Segoe UI'; $BODYB = 'Segoe UI Semibold'

function New-Canvas([bool]$clear) {
    $bmp = New-Object System.Drawing.Bitmap($W, $H, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAliasGridFit'; $g.InterpolationMode = 'HighQualityBicubic'
    $g.PixelOffsetMode = 'HighQuality'
    if ($clear) { $g.Clear([System.Drawing.Color]::Transparent) } else { $g.Clear((Col $INK)) }
    return , @($bmp, $g)
}
function Save-Canvas($c, [string]$path) { $c[1].Dispose(); $c[0].Save($path, [System.Drawing.Imaging.ImageFormat]::Png); $c[0].Dispose() }
function RoundPath([float]$x, [float]$y, [float]$w, [float]$h, [float]$r) {
    $p = New-Object System.Drawing.Drawing2D.GraphicsPath
    $d = 2 * $r
    $p.AddArc($x, $y, $d, $d, 180, 90); $p.AddArc($x + $w - $d, $y, $d, $d, 270, 90)
    $p.AddArc($x + $w - $d, $y + $h - $d, $d, $d, 0, 90); $p.AddArc($x, $y + $h - $d, $d, $d, 90, 90); $p.CloseFigure()
    return $p
}
$fmt = New-Object System.Drawing.StringFormat
$fmt.Trimming = 'Word'
function Get-TextSize($g, [string]$t, $font, [float]$maxW) { $g.MeasureString($t, $font, [System.Drawing.SizeF]::new($maxW, 4000), $fmt) }
function Text($g, [string]$t, $font, [string]$color, [float]$x, [float]$y, [float]$w = 1800, [float]$h = 1000) {
    $b = New-Object System.Drawing.SolidBrush((Col $color)); $g.DrawString($t, $font, $b, [System.Drawing.RectangleF]::new($x, $y, $w, $h), $fmt); $b.Dispose()
}
function Pill($g, [string]$t, [float]$x, [float]$y, [float]$size = 22) {
    $f = F $HEAD $size
    $s = Get-TextSize $g $t $f 1000
    $p = RoundPath $x $y ($s.Width + 22) ($s.Height + 8) (($s.Height + 8) / 2)
    $b = New-Object System.Drawing.SolidBrush((Col $CYANDK 70)); $g.FillPath($b, $p); $b.Dispose()
    $pen = New-Object System.Drawing.Pen((Col $CYAN 170), 1.5); $g.DrawPath($pen, $p); $pen.Dispose()
    Text $g $t $f $CYAN ($x + 11) ($y + 4)
    return $s.Height + 8
}

# --- caption overlay: a dark panel under the HUD's top bar, kicker pill + sentence ------------------------------------
# 'top': under the top bar, left; 'bottomleft': above the DRIVE card (the pilot segments, where the top centre is Claude's card)
function Render-Caption([string]$kicker, [string]$text, [string]$path, [string]$place = 'top') {
    $c = New-Canvas $true; $g = $c[1]
    $pad = 24
    if ($place -eq 'bottomleft') { $x = 24; $maxText = 600 } else { $x = 96; $maxText = 1080 }
    $fk = F $HEAD 21; $ft = F $BODY 31
    $sk = Get-TextSize $g $kicker $fk 1000
    $st = Get-TextSize $g $text $ft $maxText
    $pw = [Math]::Max($sk.Width + 22, $st.Width) + 2 * $pad
    $ph = $pad + ($sk.Height + 8) + 10 + $st.Height + $pad - 4
    if ($place -eq 'bottomleft') { $y = 940 - $ph } else { $y = 70 }
    $panel = RoundPath $x $y $pw $ph 14
    $b = New-Object System.Drawing.SolidBrush((Col $INK 228)); $g.FillPath($b, $panel); $b.Dispose()
    $pen = New-Object System.Drawing.Pen((Col $CYAN 60), 1.2); $g.DrawPath($pen, $panel); $pen.Dispose()
    $kh = Pill $g $kicker ($x + $pad) ($y + $pad - 2) 21
    Text $g $text $ft 'FFFFFF' ($x + $pad) ($y + $pad + $kh + 8) ($maxText + 4) 600
    Save-Canvas $c $path
}

# --- cards ---------------------------------------------------------------------------------------------------------
function Card-Title([string]$path) {
    $c = New-Canvas $false; $g = $c[1]
    [void](Pill $g 'DEMO' 120 330 24)
    Text $g 'Break My Bot' (F $HEAD 112) 'FFFFFF' 112 378
    Text $g 'A world model that notices when physics changes' (F $BODY 40) $SOFT 120 520 820
    Text $g 'Unitree Go2  ·  Isaac Lab → ONNX → Unity' (F $BODY 26) $MUTED 120 660 800
    Text $g 'Changfeng Wang  ·  Northeastern University' (F $BODY 26) $MUTED 120 700 800
    $hero = [System.Drawing.Image]::FromFile((Join-Path $repo 'presentation\assets\hero.png'))
    $hw = 860; $hh = [int]($hw * $hero.Height / $hero.Width); $hx = 960; $hy = [int](($H - $hh) / 2)
    $clip = RoundPath $hx $hy $hw $hh 18
    $g.SetClip($clip); $g.DrawImage($hero, $hx, $hy, $hw, $hh); $g.ResetClip()
    $pen = New-Object System.Drawing.Pen((Col $CYAN 90), 2); $g.DrawPath($pen, $clip); $pen.Dispose(); $hero.Dispose()
    Save-Canvas $c $path
}
function Card-Section([string]$num, [string]$title, [string]$line, [string]$path) {
    $c = New-Canvas $false; $g = $c[1]
    Text $g $num (F $HEAD 150) $CYANDK 150 340
    Text $g $title (F $HEAD 78) 'FFFFFF' 330 372 1400
    Text $g $line (F $BODY 34) $SOFT 336 482 1300
    Save-Canvas $c $path
}
function Card-Ladder([string]$path) {
    $c = New-Canvas $false; $g = $c[1]
    Text $g 'The ten-level ladder' (F $HEAD 56) 'FFFFFF' 160 58
    Text $g 'Ordered by measured difficulty. Claude Haiku 5.5: 22/30 runs reach the goal with the map, 15/30 with the camera.' (F $BODY 28) $SOFT 162 134 1600
    $img = [System.Drawing.Image]::FromFile((Join-Path $repo 'report\material\levels\images\overview.png'))
    $srcTop = 52
    $src = [System.Drawing.Rectangle]::new(0, $srcTop, $img.Width, $img.Height - $srcTop)
    $dw = 1500; $dh = [int]($dw * $src.Height / $src.Width); $dx = 210; $dy = 210
    $panel = RoundPath ($dx - 12) ($dy - 12) ($dw + 24) ($dh + 24) 16
    $b = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::White); $g.FillPath($b, $panel); $b.Dispose()
    $g.DrawImage($img, [System.Drawing.Rectangle]::new($dx, $dy, $dw, $dh), $src, $px); $img.Dispose()
    Save-Canvas $c $path
}
function Card-End([string]$path) {
    $c = New-Canvas $false; $g = $c[1]
    [void](Pill $g 'RESULTS' 160 150 24)
    Text $g 'What the demo showed, measured' (F $HEAD 64) 'FFFFFF' 154 200
    $rows = @(
        @('Surprise', 'Pushes flagged in the same step; ice at μ 0.05 within 2 s in 96 % of cases (Isaac).'),
        @('Foresight', 'Fall prediction AUROC 0.97–0.999, against 0.90–0.95 for a tilt baseline.'),
        @('Transfer', 'Policy v2 keeps 92–97 % survival in Unity physics (95–98 % in Isaac).'),
        @('Terrain risk', 'Slowing down where the risk is high cut v2''s falls per 100 m by 36–46 %.'),
        @('Claude pilot', 'Ten-level ladder: 22/30 with the map, 15/30 with only the camera.')
    )
    $y = 330
    foreach ($r in $rows) {
        Text $g $r[0] (F $HEAD 30) $CYAN 160 ($y + 2) 300
        Text $g $r[1] (F $BODY 31) 'FFFFFF' 420 $y 1360
        $y += 88
    }
    Text $g 'github.com/longwindwang1/Break_my_bot' (F $BODY 28) $MUTED 160 900 1000
    Save-Canvas $c $path
}

Write-Host 'cards...'
Card-Title (Join-Path $cards 'title.png')
Card-Section '1' 'Disturb the robot' 'Pushes, balls, payloads, tugs and ice: the world model reports each surprise and predicts falls.' (Join-Path $cards 'sec1.png')
Card-Section '2' 'Build levels, read the ground' 'Stairs, rough ground, hidden pits, and a terrain-risk model that sees danger ahead.' (Join-Path $cards 'sec2.png')
Card-Section '3' 'Claude as the pilot' 'An LLM drives the Go2 through tools; the world model checks every order first.' (Join-Path $cards 'sec3.png')
Card-Ladder (Join-Path $cards 'ladder.png')
Card-End (Join-Path $cards 'end.png')
if ($CardsOnly) { Write-Host "cards in $cards"; return }

# --- parts -----------------------------------------------------------------------------------------------------------
$ffmpeg = 'ffmpeg'
$enc = @('-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-r', "$FPS")
function Inv([double]$v) { $v.ToString('0.###', [Globalization.CultureInfo]::InvariantCulture) }

function Part-Card([string]$png, [double]$seconds, [string]$mp4) {
    $fo = Inv ($seconds - 0.45)
    & $ffmpeg -v error -y -loop 1 -framerate $FPS -t (Inv $seconds) -i $png -vf "format=yuv420p,fade=t=in:st=0:d=0.45,fade=t=out:st=${fo}:d=0.45" @enc $mp4
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed on $png" }
}

# Claude's live card (top centre of the HUD) enlarged from the full-resolution frame, so its reasoning and orders can be read:
# crop = fractions of the source frame (x, y, w, h); the inset is $ZoomW px wide, centred, its top at $ZoomY.
$ZoomCrop = @(0.276, 0.092, 0.448, 0.262); $ZoomW = 1320; $ZoomY = 56
$PilotSegments = @('pilot_map', 'pilot_camera'); $PilotTail = 1.6

function Part-Segment([string]$name, [string]$mp4) {
    $dir = Join-Path $Root $name
    $meta = Get-Content (Join-Path $dir 'captions.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $len = $meta.frames / $FPS
    $pilot = $PilotSegments -contains $name
    # a pilot segment ends $PilotTail s after the round ends (notes: "round: reached, 23.4 s", challenge time = segment time),
    # and the inset fades out as the round ends: the card then fills with the model's end-of-round summary
    $tRound = $null
    if ($pilot) {
        foreach ($note in $meta.notes) {
            if ($note -match 'round: \w+, ([\d.]+) s') { $tRound = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture) }
        }
        if ($null -ne $tRound) { $len = [Math]::Min($len, $tRound + $PilotTail) }
    }
    $inputs = @('-framerate', "$FPS", '-i', (Join-Path $dir 'f%05d.png'))
    $filters = New-Object System.Collections.Generic.List[string]
    if ($pilot) {
        $cx, $cy, $cw, $ch = $ZoomCrop
        $zh = [int]([Math]::Round($ZoomW * $ch * 9 / ($cw * 16) / 2) * 2)
        $zx = [int](($W - $ZoomW - 6) / 2)
        $zEnd = if ($null -ne $tRound) { $tRound + 0.15 } else { $len - 0.3 }
        $filters.Add("[0:v]split[src][zsrc]")
        $filters.Add("[src]scale=${W}:${H}:flags=lanczos,format=rgba[base]")
        $filters.Add("[zsrc]crop=iw*$(Inv $cw):ih*$(Inv $ch):iw*$(Inv $cx):ih*$(Inv $cy),scale=${ZoomW}:${zh}:flags=lanczos,pad=iw+6:ih+6:3:3:color=0x4FC3F7,format=rgba," +
            "fade=t=in:st=0.8:d=0.3:alpha=1,fade=t=out:st=$(Inv $zEnd):d=0.3:alpha=1[zoom]")
        $filters.Add("[base][zoom]overlay=${zx}:${ZoomY}:enable='between(t,0.8,$(Inv ($zEnd + 0.3)))'[v0]")
    } else {
        $filters.Add("[0:v]scale=${W}:${H}:flags=lanczos,format=rgba[v0]")
    }
    $last = 'v0'; $i = 0
    foreach ($cap in $meta.captions) {
        $a = [double]$cap.from; $b = [Math]::Min([double]$cap.to, $len)
        if ($b - $a -lt 0.5) { continue }
        $i++
        $png = Join-Path $dir ("cap_{0}.png" -f $i)
        Render-Caption $cap.kicker $cap.text $png $(if ($pilot) { 'bottomleft' } else { 'top' })
        $inputs += @('-loop', '1', '-framerate', "$FPS", '-t', (Inv $len), '-i', $png)
        $fadeOut = Inv ([Math]::Max($a, $b - 0.3))
        $filters.Add("[${i}:v]format=rgba,fade=t=in:st=$(Inv $a):d=0.3:alpha=1,fade=t=out:st=${fadeOut}:d=0.3:alpha=1[c$i]")
        $filters.Add("[$last][c$i]overlay=0:0:enable='between(t,$(Inv $a),$(Inv $b))'[v$i]")
        $last = "v$i"
    }
    $fo = Inv ($len - 0.4)
    $filters.Add("[$last]fade=t=in:st=0:d=0.4,fade=t=out:st=${fo}:d=0.4,format=yuv420p[out]")
    & $ffmpeg -v error -y @inputs -filter_complex ($filters -join ';') -map '[out]' -t (Inv $len) @enc $mp4
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed on segment $name" }
    Write-Host ("  {0}: {1:0.0} s, {2} captions ({3})" -f $name, $len, $i, $meta.ended)
}

# the running order: cards and segments
$plan = @(
    @('card', 'title', 4.0), @('seg', 'intro'),
    @('card', 'sec1', 2.6), @('seg', 'disturb'), @('seg', 'ice'), @('seg', 'fall'),
    @('card', 'sec2', 2.6), @('seg', 'build'), @('seg', 'hidden_pit'), @('seg', 'risk'), @('seg', 'camera_ice'),
    @('card', 'sec3', 2.6), @('seg', 'pilot_map'), @('seg', 'pilot_camera'),
    @('card', 'ladder', 6.0), @('card', 'end', 7.0)
)
$list = New-Object System.Collections.Generic.List[string]
$n = 0
foreach ($step in $plan) {
    $n++
    $mp4 = Join-Path $parts ("{0:D2}_{1}.mp4" -f $n, $step[1])
    if ($step[0] -eq 'card') {
        Part-Card (Join-Path $cards ($step[1] + '.png')) $step[2] $mp4
    } else {
        $dir = Join-Path $Root $step[1]
        if (-not (Test-Path (Join-Path $dir 'captions.json'))) { Write-Warning "segment $($step[1]) not recorded yet: skipped"; continue }
        if ($Only.Count -eq 0 -or $Only -contains $step[1] -or -not (Test-Path $mp4)) { Part-Segment $step[1] $mp4 }
    }
    $list.Add("file '" + $mp4.Replace('\', '/') + "'")
}
$listFile = Join-Path $parts 'list.txt'
[IO.File]::WriteAllLines($listFile, $list)
Write-Host "joining $($list.Count) parts..."
& $ffmpeg -v error -y -f concat -safe 0 -i $listFile -c:v libx264 -preset slow -crf $Crf -pix_fmt yuv420p -r $FPS -movflags +faststart $Out
if ($LASTEXITCODE -ne 0) { throw 'ffmpeg failed on the final join' }
$d = & ffprobe -v error -show_entries format=duration -of csv=p=0 $Out
Write-Host ("saved {0} ({1:0.0} s, {2:0.0} MB)" -f $Out, [double]$d, ((Get-Item $Out).Length / 1MB))

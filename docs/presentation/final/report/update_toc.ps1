# 기말보고서 목차 쪽 번호 채우기 (Windows + Microsoft Word 필요)
# make_report.py 로 docx를 만든 뒤 한 번 실행한다:
#   powershell -ExecutionPolicy Bypass -File docs/presentation/final/report/update_toc.ps1 [docx 경로]
# Word가 없거나 Mac이면: Word에서 목차를 오른쪽 클릭 -> 필드 업데이트 -> 목차 전체 업데이트
param([string]$Docx)
if (-not $Docx) {
  $repo = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
  $Docx = (Get-ChildItem (Join-Path $repo "docs\logs\기말보고서\*.docx") | Select-Object -First 1).FullName
}
$w = New-Object -ComObject Word.Application; $w.Visible = $false
$d = $w.Documents.Open((Resolve-Path $Docx).Path)
# 목차 스타일(목차 1, 목차 2): 줄간격을 줄여 한 쪽에 들어가게
foreach ($id in -20, -21) {
  $s = $d.Styles.Item($id)
  $s.Font.Name = "맑은 고딕"; $s.Font.Size = 10.5
  $s.ParagraphFormat.LineSpacingRule = 0; $s.ParagraphFormat.SpaceBefore = 0; $s.ParagraphFormat.SpaceAfter = 4
}
$d.Styles.Item(-20).Font.Bold = $true; $d.Styles.Item(-20).ParagraphFormat.SpaceBefore = 6
$toc = $d.TablesOfContents.Item(1); $toc.Update(); $d.Repaginate()
# 목차 뒤에 남는 빈 문단이 다음 쪽으로 밀려 빈 쪽이 생기지 않게 아주 작게
$after = $d.Range($toc.Range.End, $toc.Range.End).Paragraphs.Item(1)
$after.Range.Font.Size = 1; $after.SpaceAfter = 0; $after.SpaceBefore = 0; $after.LineSpacingRule = 4; $after.LineSpacing = 1
$d.Repaginate(); $toc.Update(); $d.Repaginate()
$d.Save()
"pages: " + $d.ComputeStatistics(2)
$d.Close([ref]0); $w.Quit()

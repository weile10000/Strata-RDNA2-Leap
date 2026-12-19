param([ValidateSet("a","b","c","d","e")][string]$Variant="e")
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:EXE="r510$Variant"
$env:EXTRA='{}'
switch ($Variant) {
 'a' { $env:ROUTE="BBVVVBBV" }
 'b' { $env:ROUTE="VBVVVXVYV1V2V4V6V8VYVXVVVBVBVV" }
 'c' { $env:ROUTE="VBVVVXVYV1V2V4V6V8VYVXVVVBVBVV" }
 'd' { $env:ROUTE='VB'+'VV'*5
       $env:EXTRA='{"STRATA_R510_PRECISE":"000001010000"}' }
 'e' { $env:ROUTE='VB'+'VV'*10
       $env:EXTRA='{"STRATA_R510_PHASE":"0000010203040403020100"}' }
}
$env:STRATA_DF2_ALLOW_HIP='1'
python -X utf8 run.py ('q'+'12'*[int]($env:ROUTE.Length/2)+'_fixkeepwidetap1') 1536
exit $LASTEXITCODE

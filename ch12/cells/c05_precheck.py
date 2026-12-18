# c05_precheck
# 공개 전 점검: 키·.env·원 데이터·저장 응답·LICENSE(경고만)
warnings = sm.precheck_repo("report")
if warnings.empty:
    print("경고 없음")
else:
    show(warnings)

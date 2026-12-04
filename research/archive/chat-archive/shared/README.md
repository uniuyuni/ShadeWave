# 共通数値・検証契約
既存 [P0統合仕様](../../../../docs/color-editing-integration-p0.md) を参照。scene-linear ProPhoto RGB D50 float32、XYZ D50→Bradford D65→signed OKLab、整合逆変換。負値と1超を保持。作業域と出力色域、RAW飽和とWB超過を区別。ICCを保持。無編集exact identity、非有限値契約、同じ確定パラメータのpreview/export、旧sidecar・HSL互換、M1性能を検証。実験sRGB/8bitを直接製品移植しない。主観評価は同位置A/B、倍率・照明固定。数値指標は自然さの証明ではない。原著再現や新規性・市販超越は未確定。

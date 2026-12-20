# API学習の文書入口

[学習パス](learning_path/Kong_14days.md) ｜ [日別の判断メモ](notes/README.md) ｜ [学習の始め方](../README.md)

## 設計書一覧

- [API学習フォルダ設計](design/overall/api_layout.md)

## 管理対象物の一覧

構成変更時は下表、設計変更時は設計書一覧を更新する。自作関数、テーブル、Job、DsBは現在いずれも0件。初回追加時に該当一覧をここからリンクする。

### 資材一覧

| 区分 | 配置先 | 用途 |
|---|---|---|
| 既存 | [book/](book/)、[learning_path/](learning_path/)、[書籍サンプル](../learning-api-styles/) | 教材と課題の原本 |
| 改修 | [AGENTS.md](../AGENTS.md)、[設計](guide/design_document.md)、[コード](guide/coding.md)、[テスト](guide/testing.md) | 学習用の作業標準 |
| 新規 | ルートとdocのREADME、上記の横断設計 | 学習手順と配置の管理 |
| 新規 | [src/balance_api/](../src/balance_api/)、[tests/](../tests/) | 各日共通の自作APIとテスト |
| 新規 | [config/kong/](../config/kong/) | 秘密値を含まないKong設定の正本 |
| 新規 | [deploy/local/](../deploy/local/)、[deploy/ec2/](../deploy/ec2/) | 環境別の起動・配置資材 |
| 新規 | [evidence/](../evidence/) | day01〜day14の必要な日だけ作成。応答、OpenAPI出力、検証ログを保存 |
| 新規 | [notes/](notes/)、[deliverables/](deliverables/) | 日別メモと最終比較表・構成図・推奨案 |

証拠は保存前にキー、証明書、トークン、個人情報を除く。PDFや実験記録を外部に公開しない。

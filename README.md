# KongとAPI Gateway選定の14日間

管理先は [dankan050104/api](https://github.com/dankan050104/api)。PDF、書籍サンプル、実験証拠はローカルで保持する。
[学習パス](doc/learning_path/Kong_14days.md)の順に架空の残高照会APIを育て、最終日に推奨構成と採用条件を説明する。[文書と資材の一覧](doc/README.md)

## Day 1 の始め方

1. [書籍PDF](doc/book/oreilly-978-4-8144-0162-8e.pdf)の4章、特に4.4.1「HTTPメッセージのヘッダーと本文」を読む。[書籍のHTTPサンプル](learning-api-styles/src/http/README.md)も参照できる。
2. 学習パスの `main.py` は [src/balance_api/](src/balance_api/) に作成する。学習パスの起動コマンドはこのディレクトリから実行する。APIは8001、後日使うKongは8000を使う。
3. 既知の口座、存在しない口座、未対応メソッドの応答を [evidence/](evidence/) の `day01/` に保存する。[Day 1 メモ](doc/notes/day01.md)に200・404・405の理由を書く。

## 書籍を引く目安

| 日程 | PDFの参照先 | 実習で考えること |
|---|---|---|
| Day 2 | 5章 REST、5.9.1 OpenAPI Specification | 利用者に保証する項目は何か |
| Day 3 | 2.1.11 リクエストの再試行 | 再送で登録が増えない条件は何か |
| Day 4〜6 | 3章 ネットワーク、4章 Webプロトコル | 接続失敗とHTTPエラーをどう見分けるか |
| Day 7〜11 | 2.3.1 暗号化、認証、認可 | 誰を識別し、どこで権限を確認するか |
| Day 12〜14 | 1章 APIの概念、2章 API設計のパターン | 実測と製品資料から何を判断できるか |

製品固有の手順と各日の完了条件は学習パスを参照する。書籍サンプルの `learning-api-styles/src/` は独立した参照用コードとして扱う。

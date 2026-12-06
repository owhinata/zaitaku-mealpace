# zaitaku-mealpace — Codex 向けプロジェクト指示

在宅介護の食卓で、喉元の小型センサにより嚥下の発生・タイミング・回数を記録し、
食事中に LED でペーシングの目安を返す装置。解析と評価は PC 側の Python。

- M1・M2: Arduino Nano RP2040 Connect（基板の IMU＋マイク）、CMake + arduino-cli、推論は Edge Impulse
  （C++ ライブラリ形式）。記録・数字・決定（`docs/decisions/0001`〜`0023`）はこの構成（Nano）のもの。
- M3 以降: Arduino UNO Q。音は咽喉マイク（IMU なしで始め、条件つきで外付けを足す。`docs/decisions/0026`）。
  Linux 側の Python で推論し、MCU 側で LED を出す。両側は RPC で結合する。MCU 側は CMake + arduino-cli
  （`docs/decisions/0025`）。

このファイルは Codex（`/codex:review` の内蔵レビュアーを含む）が毎回読む前提の要約。
正は `CLAUDE.md`。**レビュー時は、コードの正しさより先に、ここの不変条件に触れていないかを見る。**
レビューの運用は `docs/workflow.md` の「レビュー（Codex）」。

## 不変条件（違反はそれだけで BLOCKING）

1. **誤嚥の検出・診断を作らない。** 外部センサで分かるのは嚥下の有無・タイミング・喉頭の動き・
   むせまで。ラベル、評価指標、変数名、UI 文言、文書のいずれにも「誤嚥検出」
   「aspiration detection」「risk score」に相当する表現を入れない。
2. **医学的判断と自動制御を作らない。** 食形態・姿勢の指示を出さない。ベッド・車椅子を制御しない。
   装置は数値を示し、記録するだけ。
3. **Issue にない機能を作らない。** 必要なのは検出・LED・記録の3つ。ダッシュボード、設定画面、
   グラフ UI は作らない。
4. **検出器において、生の音声波形を保存も送信もしない。** 検出器は M2 以降、食卓で使う形態で、Nano のファームウェアと、
   UNO Q の Linux 側のプログラム・MCU 側のスケッチを指す。特徴量に変換した後に破棄する。波形がファイル、ログ、
   シリアル出力、デバッグ用ダンプのどこかに残る経路は違反。UNO Q の Linux 側は ALSA からメモリに取り、音声を
   ディスクに書かない（WAV・raw とも）。ログ・標準出力・ネットワーク・RPC にも波形を出さない（`docs/decisions/0025`）。
   UNO Q に配る検出器のプログラム（`device/unoq/`、`docs/decisions/0035`）はファイルを書かない。確かめのために、PC にある学習用の
   記録の音声を標準入力で受ける再生モードを持つが、読むだけで、書かない・出さない。
   記録ファームウェア（`firmware/logger/`）は開発用の計測器で、生の音声を PC に送ってよい。咽喉マイクの学習用の記録は、
   UNO Q に挿した USB オーディオアダプタから `arecord` の生の PCM を、または NZ-210C の送信機から UNO Q が A2DP で受けた音を
   `pw-record` で、ssh で PC に流し、PC で録る。もう 1 つの経路として、AudioStudio（作者の別リポジトリ xiao-esp32s3 の PC アプリ）が
   ssh で UNO Q の `audio_stream.py` を起動し、`arecord` の左 ch を `features_np.decimate3` と同じ係数で 16 kHz に間引いて標準出力で
   PC に流し、PC で 16 kHz の WAV と印（`.marks.csv`）に録ってよい（`docs/decisions/0053`）。どの経路も開発用の計測で、記録専用の経路で、
   検出器のプログラムとは別。記録の間は UNO Q に配った検出器のプログラムを動かさず（`flock` で排他）、UNO Q はディスクに音声を書かない
   （`docs/decisions/0025`・`0028`・`0030`・`0035`・`0053`）。
   PC 側の生波形は被験者ごとの規則（CLAUDE.md「データの扱い」）に従う（`docs/decisions/0005`）。
5. **生の計測データをコミットしない。** `data/raw/` は .gitignore 済み。「解析のため一時的に」も不可。
   `data/sample/` に置く見本は被験者 `self` のみ、10秒以内。
6. **公開してよい情報の線引き**（リポジトリは public。docs/、log/、Issue、コミットメッセージに適用）
   - 続柄は「家族」。年齢・性別・氏名・居住地を書かない。
   - 疾患は「神経疾患による嚥下障害と片麻痺」まで。個別の病名と服薬名を書かない。
   - 被験者 ID は `self` と `p1` のみ。
   - 本人のデータは集計値と匿名化した切り出しのみ。日付は「試用N日目」の相対表記。
7. **評価はセッション単位で分ける。** 学習と評価に同じセッションの窓が混ざる分割は違反。
   `docs/evaluation.md` の定義と合格線を、`docs/decisions/` の記録なしに変えない。
   達成率の報告には混同行列と評価に使ったセッション一覧を添える（ProtoPedia のストーリー本文は docs/decisions/0051 の例外）。
8. **実装方針**（`docs/decisions/0001`・`0025`）
   - ビルドは CMake がタスクランナーとして arduino-cli を呼ぶ構成（A案）。UNO Q では MCU 側のスケッチに当てる。
     Linux 側の Python の配置は M3 で決める（`docs/decisions/0025`）。
   - センサ入力とフレーム形式に Arduino の型を漏らさない。Arduino ライブラリの API は
     モジュールの内側だけで呼ぶ。UNO Q の RPC は Linux 側・MCU 側とも1つのモジュールの内側だけで呼ぶ。
   - M2（Nano）の推論は Edge Impulse の C++ ライブラリ形式で書き出す（Arduino ライブラリ形式ではない）。
     咽喉マイク版（UNO Q）の推論は Linux 側の Python で行い、PC 側の解析と同じコードを使う（`docs/decisions/0025`）。
   - 解析と評価は PC 側の Python で完結させる。
9. **表現。** 「VE の代替」と書かない（「VE の空白を埋める」）。LED の表示は「目安」であり
   「判定」ではない。装置の表示と文書の両方でその語を使う。

## レビュー時の作法

- 「スクリプトが動く」「数字が出た」は根拠にならない。評価の主張は `docs/evaluation.md` の定義と
  `analysis/split.py` の分割の実物で裏を取る。
- 存在しないファイル・行・計測結果を作らない。裏が取れない推測は推測として明示する。
- 指摘には、どの不変条件にどう触れるかと、具体的な修正案を付ける。
  不変条件の違反は BLOCKING、それ以外は CONCERN。
- plan レビューでは、プロンプトが指定する `VERDICT: <面>: LGTM|CONCERN|BLOCKING` の行を、面ごとに1行ずつ
  行頭から書く。この行は機械的に読まれ、BLOCKING が1つでもあれば plan は承認されない
  （`docs/decisions/0004`）。BLOCKING は不変条件の違反と `docs/evaluation.md` からの逸脱だけに使う。
- `data/raw/` と被験者 `p1` の生データを読みに行かない。レビューに必要なのはコードと文書だけ。

cmake_minimum_required(VERSION 3.16)
project(zaitaku_mealpace NONE)

# CMake はタスクランナー。中身は arduino-cli と Python（docs/decisions/0001）。
# 使い方:
#   cmake -S . -B build -DPORT=/dev/ttyACM0
#   cmake --build build --target deps     # 初回のみ
#   cmake --build build --target build
#   cmake --build build --target upload
#   SUBJECT=self COND=water DURATION=10 cmake --build build --target record
#
# record に渡す SUBJECT / COND / POSITION / BAND / DURATION は環境変数として
# tools/record.py に届く（record.py が既定値として読む）。CMake の $ENV{} は
# configure 時に評価されてしまうので、ここでは引数に展開しない。
#
# PYTHON3 には deps の pip と record が使う python を渡せる。Debian / Ubuntu の
# システム Python は pip install を拒む（PEP 668, externally-managed-environment）ので、
# その場合は venv を作って渡す:
#   python3 -m venv .venv
#   cmake -S . -B build -DPORT=/dev/ttyACM0 -DPYTHON3=$PWD/.venv/bin/python3
#
# SKETCH_NAME でビルドするスケッチ（firmware/<SKETCH_NAME>/）を選ぶ。既定は logger。
# BUILD_FLAGS は arduino-cli の build.extra_flags に渡る（C・C++・リンクの全部に付く）。既定は空。
# 計測用スケッチ（firmware/bench/、#17）は案ごとに別のビルドディレクトリで:
#   cmake -S . -B build-bench2 -DSKETCH_NAME=bench -DBUILD_FLAGS="-DBENCH_CASE=2"
#   cmake --build build-bench2 --target build
#   案1 は -DBUILD_FLAGS="-DBENCH_CASE=1 -I$PWD/firmware/bench/src -DEI_PORTING_MBED=0"
#   案1 の書き出し（ダミー）は firmware/bench/src/ に展開したときだけ置く。他の案をビルドするときは消す（arduino-cli が src/ を全部コンパイルするため。#22）
# 検出器（firmware/detector/、#24）は logger と別のビルドディレクトリで。SKETCH_NAME=detector のときは基底フラグ
# （DETECTOR_BASE_FLAGS: 書き出しの include、Arduino porting だけにする、0020 の式、PC と同じカーネル、SDK の出力はエラーだけ）
# が自動で付き、BUILD_FLAGS はその後ろに足される（追加分だけ渡す）:
#   cmake -S . -B build-detector -DSKETCH_NAME=detector -DPORT=/dev/ttyACM0 -DPYTHON3=$PWD/.venv/bin/python3
#   cmake --build build-detector --target build && cmake --build build-detector --target upload
#   計測: -DBUILD_FLAGS="-DDETECTOR_PROFILE=1"、FEAT を送らない: -DBUILD_FLAGS="-DDETECTOR_SEND_FEAT=0"
#   logger に戻す: build（SKETCH_NAME=logger）で build → upload
#   1 ホップが 250 ms を超えたときの落とし方（plan #24 第 16 節 P。docs/log 2026-09-26 の切り分け）: I2C 400 kHz と IMU の poll 4 ms は
#   既定（firmware/detector/sensors.h の DETECTOR_I2C_HZ / DETECTOR_IMU_POLL_MS。本番 1 ホップ 約 208 ms）。それでも超えるときは
#   -DBUILD_FLAGS="-O2"（利得 約 2%。人が採らないと決めた）→ DRDY 割り込み（未実装）。切り分け用の -DDETECTOR_PROF_NO_IMU=1 /
#   -DDETECTOR_PROF_NO_PDM=1 / -DDETECTOR_PROF_STOP_AFTER_MS=<ms>（その ms 以降スライスを取らず、LED の 1.0 秒の消灯を確かめる。#25）は
#   DETECTOR_PROFILE=1 のときだけ通る。
#   LED は基板の RGB（WiFiNINA。deps で入る。#25、docs/decisions/0018。firmware/detector/README.md）。
#   detector のビルドは同時に走らせない（arduino-cli がスケッチのパスでキャッシュを共有し、並列だと壊れる）。
# 表示器（firmware/indicator/、#29・#32）は Arduino UNO R4 WiFi（LED マトリクス）。SKETCH_NAME=indicator のとき FQBN は自動で
# arduino:renesas_uno:unor4wifi になる（ボードコアは deps で入る）。ビルドディレクトリは別にする。基底フラグは付かない（EI を使わない）:
#   cmake -S . -B build-indicator -DSKETCH_NAME=indicator -DPORT=/dev/ttyACM1 -DPYTHON3=$PWD/.venv/bin/python3
#   cmake --build build-indicator --target build && cmake --build build-indicator --target upload
# 書き込みの -DPORT は実体の /dev/ttyACMx を渡す。by-id のパスを渡すと bossac に serial/by-id/... が渡って失敗する（10/1 の下調べ）。
# 1200 bps のタッチの後もポート名は変わらない。ls -l /dev/serial/by-id/ で表示器（名前に UNO_WiFi_R4）の実体を確かめてから渡す（検出器に書き込まないため）。
#   遅れの計測: -DBUILD_FLAGS="-DINDICATOR_PROFILE=1"（受けるたびに 1 バイト返す）。led_rule.h は firmware/detector/ へのリンク。
#   detector と indicator のビルドは同時に走らせない（リンク先のソースを共有する）。
# UNO Q の MCU 側（firmware/unoq_mcu/、#38、docs/decisions/0035）。SKETCH_NAME=unoq_mcu のとき FQBN は自動で
# arduino:zephyr:unoq になる（コア arduino:zephyr@1.0.0 と Arduino_RouterBridge@0.4.3 は deps で入る。版は UNO Q の上の版に合わせて固定）。
# 基底フラグは付かない。書き込みは USB-C を PC に直につなぎ、arduino-cli board list で見えたポート（adb のシリアル番号の見込み）を渡す:
#   cmake -S . -B build-unoq -DSKETCH_NAME=unoq_mcu -DPORT=<ポート> -DPYTHON3=$PWD/.venv/bin/python3
#   cmake --build build-unoq --target build && cmake --build build-unoq --target upload
# Linux 側の Python（device/unoq/）は deploy-unoq で UNO Q の ~/zaitaku-mealpace-device/ に配る（DEPLOY_FILES の一覧だけ。rsync）。
# 宛先は -DUNOQ_HOST=arduino@unoq.local（既定）。つながらなければ ssh の設定か IP で:
#   cmake --build build-unoq --target deploy-unoq
#   ssh arduino@unoq.local 'python3 -B ~/zaitaku-mealpace-device/led_check.py on'

set(SKETCH_NAME "logger" CACHE STRING "firmware/ の下のスケッチ名")
# FQBN はスケッチ名で決める（人が渡す値は無い）。表示器（indicator）は UNO R4 WiFi、unoq_mcu は UNO Q、他は Nano RP2040 Connect。
# 普通の変数なので、前の configure で CACHE に残った FQBN（#29 までの build-indicator には Nano の値が残っている）は使わない。
if(SKETCH_NAME STREQUAL "indicator")
  set(FQBN "arduino:renesas_uno:unor4wifi")
elseif(SKETCH_NAME STREQUAL "unoq_mcu")
  set(FQBN "arduino:zephyr:unoq")
else()
  set(FQBN "arduino:mbed_nano:nanorp2040connect")
endif()
message(STATUS "SKETCH_NAME=${SKETCH_NAME} FQBN=${FQBN}")
set(PORT "/dev/ttyACM0" CACHE STRING "Serial port")
set(BUILD_FLAGS "" CACHE STRING "arduino-cli の build.extra_flags に渡す追加フラグ")
set(SKETCH "${CMAKE_SOURCE_DIR}/firmware/${SKETCH_NAME}")
set(BUILD_OUT "${CMAKE_BINARY_DIR}/firmware/${SKETCH_NAME}")

# 検出器の基底フラグ（plan #24 第 11 節）。他のスケッチは BUILD_FLAGS だけ（今までと同じ）
if(SKETCH_NAME STREQUAL "detector")
  set(DETECTOR_BASE_FLAGS "-I${CMAKE_SOURCE_DIR}/firmware/detector/src -DEI_PORTING_MBED=0 -DAF_PROFILE=1 -DEI_CLASSIFIER_TFLITE_ENABLE_CMSIS_NN=0 -DEI_LOG_LEVEL=1")
  set(EXTRA_FLAGS "${DETECTOR_BASE_FLAGS} ${BUILD_FLAGS}")
else()
  set(EXTRA_FLAGS "${BUILD_FLAGS}")
endif()

find_program(ARDUINO_CLI arduino-cli REQUIRED)
find_program(PYTHON3 python3 REQUIRED)

add_custom_target(deps
  COMMAND ${ARDUINO_CLI} core update-index
  COMMAND ${ARDUINO_CLI} core install arduino:mbed_nano
  COMMAND ${ARDUINO_CLI} core install arduino:renesas_uno
  COMMAND ${ARDUINO_CLI} lib install Arduino_LSM6DSOX
  COMMAND ${ARDUINO_CLI} lib install WiFiNINA
  COMMAND ${ARDUINO_CLI} core install arduino:zephyr@1.0.0
  COMMAND ${ARDUINO_CLI} lib install Arduino_RouterBridge@0.4.3
  COMMAND ${PYTHON3} -m pip install -r ${CMAKE_SOURCE_DIR}/tools/requirements.txt
  COMMENT "ボードコアとライブラリ、Python 依存の導入")

add_custom_target(build
  COMMAND ${ARDUINO_CLI} compile --fqbn ${FQBN}
          --build-property "build.extra_flags=${EXTRA_FLAGS}"
          --output-dir ${BUILD_OUT} ${SKETCH}
  COMMENT "ファームウェアのビルド")

add_custom_target(upload
  COMMAND ${ARDUINO_CLI} upload --fqbn ${FQBN} --port ${PORT} --input-dir ${BUILD_OUT} ${SKETCH}
  COMMENT "書き込み")

# baudrate は logger.ino の Serial.begin(2000000) と record.py の既定に揃えてある。
# USB CDC では値が無視される（#2 で 115200 と 2000000 を実測し、受信バイト数も
# フレーム数も同じだった）。揃えてあるのは読む人が迷わないようにするため。
add_custom_target(monitor
  COMMAND ${ARDUINO_CLI} monitor --port ${PORT} --config baudrate=2000000
  COMMENT "シリアルモニタ（デバッグ用。記録は record を使う）")

# record は環境変数 SUBJECT / COND / POSITION / BAND / DURATION を受け取る。
# 値は record.py が環境変数から読むので、ここでは引数に展開しない。
add_custom_target(record
  COMMAND ${CMAKE_COMMAND} -E env PORT=${PORT}
          ${PYTHON3} ${CMAKE_SOURCE_DIR}/tools/record.py
          --port ${PORT}
  COMMENT "記録（PC 側）。SUBJECT=self COND=water POSITION=midline-below-thyroid DURATION=10")

# UNO Q の Linux 側への配置（#38、docs/decisions/0035）。device/unoq/DEPLOY_FILES に書いたファイルだけを
# UNO Q の ~/zaitaku-mealpace-device/ に rsync で送る。一覧に絶対パス・".."・data/ の行があれば送らずに止まる。
# 一覧の各行は device/unoq/ の普通のファイルか、analysis/ の直下の普通のファイルを指すリンク（PC と同じ推論のファイル。#44）、
# または analysis/models/ の直下の .npz を指すリンク（重み。#47 の plan Q3）。
# 送る前に realpath で確かめ、data/ を含む先・analysis/ の外を指すリンク・device/unoq/ の外のファイルは止める。
# リンクは --copy-links で先の中身を送る（UNO Q の上は平らな並びの普通のファイル）。
# --delete は使わない（一覧の外は消さない。配った後に ls で一覧と一致するかを見る）。
# 記録（record）の間は配ったプログラムを動かさない（0028 決定 3）。消すときは ssh で rm -r ~/zaitaku-mealpace-device。
set(UNOQ_HOST "arduino@unoq.local" CACHE STRING "deploy-unoq の宛先（ssh の user@host）")
set(UNOQ_DEPLOY_LIST "${CMAKE_SOURCE_DIR}/device/unoq/DEPLOY_FILES")
find_program(RSYNC rsync)
# 試用ブランチ trial/hop-100ms（Issue #64、docs/decisions/0054）: このブランチからは deploy-unoq を使わない
# （UNO Q の ~/zaitaku-mealpace-device/ は R63 の評価の配置で、試しの前後でバイト単位で同じにする。0054 の I6）。
# 最初の COMMAND で止まり、後ろの COMMAND は走らない。配るのは下の deploy-unoq-trial だけ。
add_custom_target(deploy-unoq
  COMMAND sh -c "echo 'このブランチ（trial/hop-100ms、docs/decisions/0054）からは deploy-unoq を使わない（~/zaitaku-mealpace-device/ を上書きしない）。cmake --build build-unoq-trial --target deploy-unoq-trial を使う' >&2; exit 1"
  COMMAND sh -c "if grep -n -E '^/|[.][.]|(^|/)data/' \"$1\"; then echo 'DEPLOY_FILES に配れない行がある（絶対パス、..、data/）' >&2; exit 1; fi" sh ${UNOQ_DEPLOY_LIST}
  COMMAND sh -c "root=$(realpath -e \"$1\") && d=$(realpath -e \"$1/device/unoq\") && a=$(realpath -e \"$1/analysis\") || exit 1; while IFS= read -r f || [ -n \"$f\" ]; do [ -z \"$f\" ] && continue; p=\"$d/$f\"; r=$(realpath -e \"$p\") || { echo \"DEPLOY_FILES の $f が無い\" >&2; exit 1; }; case \"$(realpath --relative-to=\"$root\" \"$r\")\" in data/*|*/data/*) echo \"DEPLOY_FILES の $f は data/ の中を指す\" >&2; exit 1;; esac; if [ -L \"$p\" ]; then { [ -f \"$r\" ] && { [ \"$(dirname \"$r\")\" = \"$a\" ] || { [ \"$(dirname \"$r\")\" = \"$a/models\" ] && case \"$r\" in *.npz) true;; *) false;; esac; }; }; } || { echo \"DEPLOY_FILES の $f は analysis/ の直下の普通のファイル（または analysis/models/ の直下の .npz）を指すリンクではない\" >&2; exit 1; }; elif ! { [ -f \"$p\" ] && [ \"$(dirname \"$r\")\" = \"$d\" ]; }; then echo \"DEPLOY_FILES の $f は device/unoq/ の普通のファイルではない\" >&2; exit 1; fi; done < \"$2\"" sh ${CMAKE_SOURCE_DIR} ${UNOQ_DEPLOY_LIST}
  COMMAND ${RSYNC} -a --copy-links --files-from=${UNOQ_DEPLOY_LIST} ${CMAKE_SOURCE_DIR}/device/unoq/ ${UNOQ_HOST}:zaitaku-mealpace-device/
  COMMENT "UNO Q の Linux 側へ配る（${UNOQ_HOST}:zaitaku-mealpace-device/）"
  VERBATIM)

# 試しの配置（Issue #64、docs/decisions/0054。このブランチだけ）。deploy-unoq と同じ 2 つの検査の後、DEPLOY_FILES から
# *.service の行を除いた一覧（15 個）を UNO Q の ~/zaitaku-mealpace-trial/ に送る（宛先は固定。ユニットを試しの
# ディレクトリに置かない）。ビルドのディレクトリはワークツリーの build-unoq-trial:
#   cmake -S . -B build-unoq-trial -DSKETCH_NAME=unoq_mcu -DPYTHON3=<main の .venv>/bin/python3
#   cmake --build build-unoq-trial --target deploy-unoq-trial
# rsync の前に UNO Q の上を確かめる（ssh。決まったコマンドで、変えるのは宛先だけ）: ~/zaitaku-mealpace-trial が
# シンボリックリンクでない、あればディレクトリで、その実体が ~/zaitaku-mealpace-device の実体と違う。どれかに外れるか、
# ssh そのものが失敗すれば止まる（R63 の配置を上書きしない。0054 の I6）。
find_program(SSH ssh)
add_custom_target(deploy-unoq-trial
  COMMAND sh -c "if grep -n -E '^/|[.][.]|(^|/)data/' \"$1\"; then echo 'DEPLOY_FILES に配れない行がある（絶対パス、..、data/）' >&2; exit 1; fi" sh ${UNOQ_DEPLOY_LIST}
  COMMAND sh -c "root=$(realpath -e \"$1\") && d=$(realpath -e \"$1/device/unoq\") && a=$(realpath -e \"$1/analysis\") || exit 1; while IFS= read -r f || [ -n \"$f\" ]; do [ -z \"$f\" ] && continue; p=\"$d/$f\"; r=$(realpath -e \"$p\") || { echo \"DEPLOY_FILES の $f が無い\" >&2; exit 1; }; case \"$(realpath --relative-to=\"$root\" \"$r\")\" in data/*|*/data/*) echo \"DEPLOY_FILES の $f は data/ の中を指す\" >&2; exit 1;; esac; if [ -L \"$p\" ]; then { [ -f \"$r\" ] && { [ \"$(dirname \"$r\")\" = \"$a\" ] || { [ \"$(dirname \"$r\")\" = \"$a/models\" ] && case \"$r\" in *.npz) true;; *) false;; esac; }; }; } || { echo \"DEPLOY_FILES の $f は analysis/ の直下の普通のファイル（または analysis/models/ の直下の .npz）を指すリンクではない\" >&2; exit 1; }; elif ! { [ -f \"$p\" ] && [ \"$(dirname \"$r\")\" = \"$d\" ]; }; then echo \"DEPLOY_FILES の $f は device/unoq/ の普通のファイルではない\" >&2; exit 1; fi; done < \"$2\"" sh ${CMAKE_SOURCE_DIR} ${UNOQ_DEPLOY_LIST}
  COMMAND ${SSH} -T -o BatchMode=yes -o ConnectTimeout=5 ${UNOQ_HOST} "cd || exit 1; t=zaitaku-mealpace-trial; d=zaitaku-mealpace-device; if [ -L \"$t\" ]; then echo \"~/$t がシンボリックリンク（配らない）\" >&2; exit 1; fi; if [ -e \"$t\" ]; then if [ ! -d \"$t\" ]; then echo \"~/$t がディレクトリではない（配らない）\" >&2; exit 1; fi; rt=$(realpath -e \"$t\") || exit 1; if [ -e \"$d\" ]; then rd=$(realpath -e \"$d\") || exit 1; if [ \"$rt\" = \"$rd\" ]; then echo \"~/$t の実体が ~/$d と同じ（配らない）\" >&2; exit 1; fi; fi; fi"
  COMMAND sh -c "list=$(grep -v '[.]service$' \"$1\") || { echo 'DEPLOY_FILES から配る行が無い' >&2; exit 1; }; printf '%s\\n' \"$list\" | \"$2\" -a --copy-links --files-from=- \"$3\" \"$4\"" sh ${UNOQ_DEPLOY_LIST} ${RSYNC} ${CMAKE_SOURCE_DIR}/device/unoq/ ${UNOQ_HOST}:zaitaku-mealpace-trial/
  COMMENT "UNO Q の Linux 側へ試しを配る（${UNOQ_HOST}:zaitaku-mealpace-trial/。*.service を除く）"
  VERBATIM)

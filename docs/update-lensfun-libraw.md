# lensfun DB と LibRaw の更新

更新は `scripts/update_lensfun_libraw.py`（pixi タスク `update-lensfun-libraw`）で自動化してある。
このメモは「どこに何が組み込まれているか」と「上流がどうなっているか」の記録（2026-10-30 調査）。

## 使い方

```bash
pixi run update-lensfun-libraw --check      # 現状と上流の比較だけ（何も変更しない）
pixi run update-lensfun-libraw              # lensfun DB と LibRaw(master) を更新して再ビルド
pixi run update-lensfun-libraw --verify-raw a.RAF b.ARW   # 更新前後で現像結果を比較
pixi run update-lensfun-libraw --only lensfun
pixi run update-lensfun-libraw --only libraw --libraw-ref 0.22-stable   # 安定版系列に戻す
pixi run update-lensfun-libraw --only libraw --no-build   # ソース差し替えだけ
```

実行後に表示されるもの:

- lensfun: 追加 / 削除 / 変更されたカメラとレンズの一覧（XML を意味単位で比較）、ファイル単位の stat
- LibRaw: 版と sha の変化、SHLIB（ABI）の変化、上流コミット一覧、Changelog の追加行、ソースと公開ヘッダ `libraw/` の stat
- `--verify-raw` 指定時: RAW ごとに、raw データ・メタデータ・現像出力（アプリと同じ `postprocess` 引数）が一致するか。一致しなければ差の大きさ
- 最後に ShadeWave リポジトリの `git status` / `git diff --stat`（`setup.sh` のピンの変化が見える）

完全な差分は `.pixi/update-reports/<日時>/` に保存される（新しい 5 件を保持）。
旧版は `.pixi/update-backups/` に 1 世代だけ残る。ビルドか検証に失敗したら旧ソースに戻して再ビルドする。

更新後に .app を作り直す場合は `pixi run build-macos-app`（下記のとおり lensfun DB もここで同梱される）。

## LibRaw の組み込み状況

| 項目 | 場所 |
| --- | --- |
| ソース | `external/libraw_enhanced/external/LibRaw-master/`（git 管理外のただのディレクトリ。ShadeWave でも libraw_enhanced でも gitignore 対象） |
| 現在のコミット | 上記ディレクトリの `.shadewave-libraw.json`（更新スクリプトと setup.sh が書く） |
| ビルド | `pixi run build-libraw` → `.pixi/libraw-install/`（毎回作り直す） |
| 拡張の再リンク | `pixi run install-libraw-enhanced` → `external/libraw_enhanced/libraw_enhanced/_core*.so` が `@rpath/libraw.<SHLIB>.dylib` を参照 |
| 新規セットアップ時の版 | `setup.sh` の `local libraw_ref="<sha>"`（更新スクリプトが書き換える） |

- ShadeWave が使うのは `external/libraw_enhanced` の方。`~/LibraryProjects/libraw_enhanced`（開発用 checkout）には LibRaw のソースが無く、ShadeWave からは参照されない。
- libraw_enhanced は LibRaw の公開 API（`libraw/libraw.h`）だけを使い、LibRaw のソースにローカルパッチは無い（0.22.1 の配布物と比較して確認済み）。ソースを差し替えて再ビルドすれば更新できる。
- libraw_enhanced 本体（uniuyuni/libraw_enhanced）は更新スクリプトが origin と比べて報告するだけで、pull はしない。

### 上流 LibRaw の構成（重要）

- `master` と `0.22-stable` は別系統。タグ 0.22.1 / 0.22.2 / 0.22.3 は `0.22-stable` 側にある。
- master の `libraw_version.h` は 0.22.0（SHLIB 26）のまま更新されていない。0.22.1（SHLIB 25）から master に移ると、表示上の版番号は下がり SHLIB は変わる。スクリプトは警告を出すが、異常ではない。
- 0.22-stable の修正コミットは、件名で照合するとすべて master にも入っている（stable にしか無いのは版番号と Changelog のコミットだけ）。master の方が新カメラ対応などで先行している。
- 0.22.2 / 0.22.3 は GitHub の Releases に載っていない。`releases/latest` API では 0.22.1 が最新に見えるので、版の判定には `git ls-remote` のタグを使う。

## lensfun の組み込み状況

| 項目 | 内容 |
| --- | --- |
| ライブラリ | pip の `lensfunpy`（1.18.0。liblensfun 0.3.4 を同梱）。`requirements.txt` で版の指定なし |
| 同梱 DB | `site-packages/lensfunpy/db_files/*.xml`。lensfun 0.3.4 リリース時（2023-07）のデータで古い |
| ユーザー DB | `~/.local/share/lensfun/updates/version_1/`（`$XDG_DATA_HOME` があればその下）。更新スクリプトの書き込み先 |
| 読み込み順 | `lensfunpy.Database()` は同梱 DB → ユーザー DB の順に読み、後に読んだ方が同じ項目を上書きする |
| .app | PyInstaller の hook が同梱 DB を `Contents/Resources/lensfunpy/db_files` に入れる。`build_macos_app_pyinstaller.py` の `_bundle_updated_lensfun_db` がそれをユーザー DB で置き換える（ユーザー DB が無ければ同梱 DB のまま） |

- DB の形式は liblensfun の版で決まる: 0.3.x は version 1、0.3.95 以降（lensfun master）は version 2。lensfun の git master にある `data/db` は version 2 なので、lensfunpy 1.18.0 では読めない。
- 公式配布: `https://lensfun.github.io/db/versions.json`（`[timestamp, [配布中の形式], [別サーバ]]`）と `version_<N>.tar.bz2`。上流 master の DB を各形式に変換したもので、ほぼ毎日更新される。予備サーバは `https://wilson.bronger.org/lensfun-db/`。
- 以前は Homebrew の `lensfun-update-data`（`/opt/homebrew/bin`）で更新していた。やっていることはこのスクリプトの lensfun 部分と同じ。
- 新しい `lensfunpy` が PyPI に出たらスクリプトが知らせる（自動では上げない）。上げるときは `pixi run python -m pip install -U lensfunpy` を実行し、`--check` で DB の形式番号が変わっていないか確認する。

## 手動でやる場合

1. LibRaw: `https://github.com/LibRaw/LibRaw/archive/<sha>.tar.gz` を展開して `LibRaw-master` と入れ替え、`pixi run build-libraw` と `pixi run install-libraw-enhanced` を実行する。setup.sh の `libraw_ref` も同じ sha に揃える。
2. lensfun: `version_1.tar.bz2` を `~/.local/share/lensfun/updates/version_1/` に展開し、`versions.json` の timestamp を `timestamp.txt` に書く。

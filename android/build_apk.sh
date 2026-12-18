#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANDROID_DIR="$ROOT_DIR/android"
SDK_DIR="${ANDROID_HOME:-$HOME/Android/Sdk}"
BUILD_TOOLS="$SDK_DIR/build-tools/35.0.0"
PLATFORM_JAR="$SDK_DIR/platforms/android-35/android.jar"
ECJ_JAR="${ECJ_JAR:-/home/siege/Projects/Dataset_Creator/android/tools/ecj.jar}"

BUILD_DIR="$ANDROID_DIR/build"
GEN_DIR="$BUILD_DIR/gen"
OBJ_DIR="$BUILD_DIR/obj"
DEX_DIR="$BUILD_DIR/dex"
RES_FLAT="$BUILD_DIR/res.zip"
ASSETS_DIR="$BUILD_DIR/assets"
DIST_DIR="$ROOT_DIR/dist"
KEYSTORE="$ANDROID_DIR/debug.keystore"

for req in "$BUILD_TOOLS/aapt2" "$BUILD_TOOLS/d8" "$BUILD_TOOLS/zipalign" "$BUILD_TOOLS/apksigner" "$PLATFORM_JAR" "$ECJ_JAR"; do
  if [[ ! -e "$req" ]]; then
    echo "Missing required build artifact: $req" >&2
    exit 1
  fi
done

rm -rf "$BUILD_DIR"
mkdir -p "$GEN_DIR" "$OBJ_DIR" "$DEX_DIR" "$ASSETS_DIR/www" "$DIST_DIR"

echo "[1/6] Bundling camera web UI assets..."
cp -r "$ANDROID_DIR/www/." "$ASSETS_DIR/www/"

echo "[2/6] Compiling Android resources (aapt2)..."
"$BUILD_TOOLS/aapt2" compile --dir "$ANDROID_DIR/res" -o "$RES_FLAT"
"$BUILD_TOOLS/aapt2" link \
  -o "$BUILD_DIR/app-unaligned.apk" \
  -I "$PLATFORM_JAR" \
  --manifest "$ANDROID_DIR/AndroidManifest.xml" \
  --java "$GEN_DIR" \
  -A "$ASSETS_DIR" \
  "$RES_FLAT"

echo "[3/6] Compiling Java sources (ecj -> Java 8 bytecode)..."
JAVA_FILES=()
while IFS= read -r -d '' f; do
  JAVA_FILES+=("$f")
done < <(find "$ANDROID_DIR/src" "$GEN_DIR" -name '*.java' -print0)

java -jar "$ECJ_JAR" \
  -source 1.8 \
  -target 1.8 \
  -nowarn \
  -bootclasspath "$PLATFORM_JAR:$BUILD_TOOLS/core-lambda-stubs.jar" \
  -d "$OBJ_DIR" \
  "${JAVA_FILES[@]}"

echo "[4/6] Converting bytecode to DEX (d8)..."
CLASS_FILES=()
while IFS= read -r -d '' f; do
  CLASS_FILES+=("$f")
done < <(find "$OBJ_DIR" -name '*.class' -print0)

"$BUILD_TOOLS/d8" \
  --lib "$PLATFORM_JAR" \
  --min-api 26 \
  --output "$DEX_DIR" \
  "${CLASS_FILES[@]}"

echo "[5/6] Packaging classes.dex & aligning APK..."
python3 - "$BUILD_DIR/app-unaligned.apk" "$DEX_DIR/classes.dex" <<'PY'
import sys, zipfile
apk_path, dex_path = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(apk_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(dex_path, arcname="classes.dex")
PY

"$BUILD_TOOLS/zipalign" -f -p 4 "$BUILD_DIR/app-unaligned.apk" "$BUILD_DIR/app-aligned.apk"

echo "[6/6] Signing APK..."
if [[ ! -f "$KEYSTORE" ]]; then
  keytool -genkeypair -v \
    -keystore "$KEYSTORE" \
    -storepass android \
    -alias kennycamera \
    -keypass android \
    -keyalg RSA \
    -keysize 2048 \
    -validity 10000 \
    -dname "CN=KennyCamera, OU=Mobile, O=Kenny, L=Local, S=Local, C=US" >/dev/null 2>&1
fi

OUT_APK="$DIST_DIR/KennyCamera.apk"
"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-key-alias kennycamera \
  --ks-pass pass:android \
  --key-pass pass:android \
  --out "$OUT_APK" \
  "$BUILD_DIR/app-aligned.apk"

echo ""
echo "Build succeeded: $OUT_APK"
ls -lh "$OUT_APK"

#!/bin/bash
# HT26 模型权重下载脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/models"
mkdir -p "$MODELS_DIR"

echo "========================================"
echo "HT26 模型权重下载"
echo "========================================"

# --- Monodepth2 ---
echo ""
echo "[1/3] 检查 Monodepth2 权重..."
MONO_DIR_NAME="mono+stereo_640x192"
MONO_DIR_ALT="mono_stereo_640x192"

# If already in the expected location, nothing to do
if [ -f "$MODELS_DIR/$MONO_DIR_NAME/encoder.pth" ] && [ -f "$MODELS_DIR/$MONO_DIR_NAME/depth.pth" ]; then
    echo "✅ Monodepth2 权重已存在"
else
    # If alternate directory exists (underscore), rename it to expected name
    if [ -d "$MODELS_DIR/$MONO_DIR_ALT" ]; then
        echo "ℹ️  发现 $MONO_DIR_ALT，重命名为 $MONO_DIR_NAME"
        mv "$MODELS_DIR/$MONO_DIR_ALT" "$MODELS_DIR/$MONO_DIR_NAME"
    fi

    # If there are loose files in models/temp_mono, move them into the expected dir
    if [ -d "$MODELS_DIR/temp_mono" ]; then
        if [ -d "$MODELS_DIR/temp_mono/$MONO_DIR_NAME" ]; then
            echo "ℹ️  从 temp_mono 移动 $MONO_DIR_NAME 到 models/"
            mv "$MODELS_DIR/temp_mono/$MONO_DIR_NAME" "$MODELS_DIR/"
            rm -rf "$MODELS_DIR/temp_mono"
        elif [ -d "$MODELS_DIR/temp_mono/$MONO_DIR_ALT" ]; then
            echo "ℹ️  从 temp_mono 移动 $MONO_DIR_ALT 并重命名为 $MONO_DIR_NAME"
            mv "$MODELS_DIR/temp_mono/$MONO_DIR_ALT" "$MODELS_DIR/$MONO_DIR_NAME"
            rm -rf "$MODELS_DIR/temp_mono"
        else
            # temp_mono 里可能包含直接的 .pth 文件
            if [ -f "$MODELS_DIR/temp_mono/encoder.pth" ] || [ -f "$MODELS_DIR/temp_mono/depth.pth" ]; then
                echo "ℹ️  从 temp_mono 整理权重到 $MONO_DIR_NAME"
                mkdir -p "$MODELS_DIR/$MONO_DIR_NAME"
                mv "$MODELS_DIR/temp_mono"/* "$MODELS_DIR/$MONO_DIR_NAME/" || true
                rm -rf "$MODELS_DIR/temp_mono"
            fi
        fi
    fi

    # After handling existing artifacts, check again
    if [ -f "$MODELS_DIR/$MONO_DIR_NAME/encoder.pth" ] && [ -f "$MODELS_DIR/$MONO_DIR_NAME/depth.pth" ]; then
        echo "✅ Monodepth2 权重已整理完成"
    else
        echo "⬇️  尝试下载 Monodepth2 $MONO_DIR_NAME..."
        cd "$MODELS_DIR"
        ZIP_OUT="${MONO_DIR_ALT}.zip"
        URLS=(
            "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono%2Bstereo_640x192.zip"
            "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono+stereo_640x192.zip"
            "https://github.com/nianticlabs/monodepth2/releases/download/v0.1/mono+stereo_640x192.zip"
        )
        if command -v wget &> /dev/null; then
            downloaded=0
            for u in "${URLS[@]}"; do
                echo "尝试: $u"
                if wget -q --show-progress "$u" -O "$ZIP_OUT"; then
                    downloaded=1
                    break
                else
                    echo "下载失败：$u"
                fi
            done
            if [ $downloaded -ne 1 ]; then
                echo "❌ 所有尝试的 Monodepth2 下载地址均失败，请手动下载并放置到 $MODELS_DIR/$MONO_DIR_NAME/"
                exit 1
            fi
        else
            echo "⚠️ 未找到 wget，请手动下载 Monodepth2 权重并放置到 $MODELS_DIR/$MONO_DIR_NAME/"
            exit 1
        fi

        unzip -q "$ZIP_OUT" -d temp_mono || {
            echo "❌ 解压失败，可能是 zip 文件格式或目录命名不同，请手动解压查看"
            exit 1
        }

        # handle different folder names inside the zip
        if [ -d "temp_mono/$MONO_DIR_NAME" ]; then
            mv "temp_mono/$MONO_DIR_NAME" "$MODELS_DIR/"
        elif [ -d "temp_mono/$MONO_DIR_ALT" ]; then
            mv "temp_mono/$MONO_DIR_ALT" "$MODELS_DIR/$MONO_DIR_NAME"
        else
            # maybe zip contains files directly
            mkdir -p "$MODELS_DIR/$MONO_DIR_NAME"
            mv temp_mono/* "$MODELS_DIR/$MONO_DIR_NAME/" || true
        fi
        rm -rf temp_mono "$ZIP_OUT"
        echo "✅ Monodepth2 下载并整理完成"
    fi
fi

# --- Monodepth2 源码 ---
echo ""
echo "[2/3] 检查 Monodepth2 源码..."
if [ -d "$MODELS_DIR/monodepth2" ]; then
    echo "✅ Monodepth2 源码已存在"
else
    echo "⬇️  克隆 Monodepth2 源码..."
    cd "$MODELS_DIR"
    git clone --depth 1 https://github.com/nianticlabs/monodepth2.git || {
        echo "❌ 克隆失败，请检查网络"
        exit 1
    }
    echo "✅ Monodepth2 源码克隆完成"
fi

# --- RAFT ---
echo ""
echo "[3/3] 检查 RAFT..."
RAFT_PTH="$MODELS_DIR/raft-things.pth"
RAFT_DIR="$SCRIPT_DIR/models/RAFT"

if [ -f "$RAFT_PTH" ]; then
    echo "✅ RAFT 权重已存在"
else
    echo "⚠️ 请手动下载 RAFT 权重:"
    echo "   wget https://dl.dropboxusercontent.com/s/4j0s1f9i5a5q2z0/raft-things.pth -O $RAFT_PTH"
fi

if [ -d "$RAFT_DIR" ]; then
    echo "✅ RAFT 源码已存在"
else
    echo "⬇️  克隆 RAFT 源码..."
    cd "$SCRIPT_DIR/models"
    git clone --depth 1 https://github.com/princeton-vl/RAFT.git || {
        echo "❌ 克隆失败，请检查网络"
    }
    echo "✅ RAFT 源码克隆完成"
fi

echo ""
echo "========================================"
echo "下载完成！"
echo "========================================"
echo ""
echo "模型文件:"
ls -la "$MODELS_DIR/"
echo ""
echo "如需运行测试:"
echo "   cd $SCRIPT_DIR"
echo "   python -m ht26_vision.tests.test_pipeline"

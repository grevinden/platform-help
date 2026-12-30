#!/bin/sh
# Stage the built data as GitHub Release assets and upload them.
#
#   scripts/publish-data.sh                       # data/db, data/sidecar, data/containers
#   TAG=data-8.3.27.2490 scripts/publish-data.sh  # explicit release tag
#
# Archives larger than 1.9 GiB are cut into numbered parts, because GitHub
# rejects release assets of 2 GiB and more.  The downloader puts the archive
# back together with `cat`, and SHA256SUMS.txt covers both the parts and the
# reconstructed archive.
set -eu

DB=${DB:-data/db}
SIDECAR=${SIDECAR:-data/sidecar}
CONTAINERS=${CONTAINERS:-data/containers}
STAGE=${STAGE:-data/release}
PART_SIZE=${PART_SIZE:-1900m}
PART_BYTES=${PART_BYTES:-1992294400}
LEVEL=${LEVEL:-3}
REPO=${REPO:-$(git remote get-url origin | sed -E 's#.*github.com[:/]##; s#\.git$##')}

for dir in "$DB" "$SIDECAR" "$CONTAINERS"; do
    [ -d "$dir" ] || { echo "missing $dir (volumes: platform-help pack)" >&2; exit 1; }
done

versions=""
for path in "$CONTAINERS"/*/; do
    version=$(basename "$path")
    case "$version" in
        [0-9]*) versions="$versions $version" ;;
    esac
done
[ -n "$versions" ] || { echo "no version directories in $CONTAINERS" >&2; exit 1; }
latest=$(for version in $versions; do echo "$version"; done | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)
TAG=${TAG:-data-$latest}

rm -rf "$STAGE"
mkdir -p "$STAGE"

pack() {
    name=$1
    source=$2
    archive=$STAGE/$name.tar.zst
    echo "packing $source"
    tar -C "$(dirname "$source")" -cf - "$(basename "$source")" | zstd -T0 -"$LEVEL" -q -o "$archive"
}

for version in $versions; do
    pack "platform-help-data-$version" "$CONTAINERS/$version"
done
pack platform-help-db "$DB"
pack platform-help-sidecar "$SIDECAR"

: > "$STAGE/SHA256SUMS.txt"
for archive in "$STAGE"/*.tar.zst; do
    # The whole archive is hashed before it is cut, so the sums file covers the
    # parts and the file the downloader rebuilds from them.
    (cd "$STAGE" && sha256sum "$(basename "$archive")" >> SHA256SUMS.txt)
    if [ "$(stat -c %s "$archive")" -gt "$PART_BYTES" ]; then
        split -b "$PART_SIZE" -d -a 2 "$archive" "$archive.part-"
        rm "$archive"
        for part in "$archive".part-*; do
            (cd "$STAGE" && sha256sum "$(basename "$part")" >> SHA256SUMS.txt)
        done
    fi
done

notes=$STAGE/../release-notes.md
# The install guide lives in docs/install.md; ship it as the release body, plus the changelog.
cp docs/install.md "$notes"

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
    echo "release $TAG already exists, uploading into it"
else
    gh release create "$TAG" --repo "$REPO" --title "Данные $latest" --notes-file "$notes"
fi

for file in "$STAGE"/* docs/changelog.md; do
    echo "uploading $(basename "$file")"
    gh release upload "$TAG" --repo "$REPO" --clobber "$file"
done
echo "https://github.com/$REPO/releases/tag/$TAG"
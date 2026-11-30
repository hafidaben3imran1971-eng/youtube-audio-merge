#!/usr/bin/env python3
"""
Publish the next ready clip from Google Drive to YouTube.

Flow:
  1. List the video files in the Drive "Clips Ready" folder, oldest first.
  2. Take the oldest one and download it through the Drive API.
  3. Ask Gemini for English SEO metadata (title / description / tags), built
     from the file name, which carries the match topic.
  4. Upload it to YouTube as a public video.
  5. Move the Drive file to the "Posted" folder, so it is never published twice.

Nothing here depends on yt-dlp or on Apps Script. Every call is an official
Google API call authenticated with credentials stored as repository secrets.

Required environment:
  GDRIVE_SERVICE_ACCOUNT_JSON  -> written to service_account.json by the workflow
  YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET / YOUTUBE_REFRESH_TOKEN
  GEMINI_API_KEY               -> optional; a file-name fallback is used without it
  CLIPS_FOLDER_ID              -> the "Clips Ready" Drive folder
  POSTED_FOLDER_ID             -> the "Posted" Drive folder (optional)
"""

import io
import json
import os
import re
import sys
import urllib.error
import urllib.request

from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
YOUTUBE_TOKEN_URI = "https://oauth2.googleapis.com/token"
SPORTS_CATEGORY_ID = "17"

# Tried in order; the first model that answers wins.
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]

SERVICE_ACCOUNT_FILE = "service_account.json"
LOCAL_CLIP = "clip.mp4"

PROMPT = """You are a YouTube SEO specialist for a football (soccer) highlights channel.

The clip's topic, taken from its file name, is:
"{topic}"

Write publishing metadata in ENGLISH ONLY, optimised so that people searching for
match results, scores and highlights find this video.

Return STRICT JSON with exactly these keys:
  "title":       at most 95 characters. Lead with the teams and the score when the
                 topic states them, phrased the way people actually search, for
                 example "Real Madrid 3-1 Barcelona | All Goals & Highlights".
                 No clickbait and no emoji at the start.
  "description": 2 to 4 short lines about the match and what happens in the clip,
                 then a blank line, then 6 to 10 relevant hashtags on one line.
  "tags":        an array of 15 to 25 lowercase search keywords: team names, the
                 competition, player names only if the topic names them, plus terms
                 like "highlights", "all goals", "extended highlights", "match recap".

Never invent a score, a competition or a result that the topic does not state.
If the topic is vague, write accurate generic football-highlights metadata instead.
Return the JSON object only, with no surrounding text.
"""


def drive_client():
    creds = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE, scopes=DRIVE_SCOPES
    )
    return build("drive", "v3", credentials=creds)


def pick_next_clip(drive, folder_id):
    """Oldest video file sitting in the Clips Ready folder, or None."""
    query = (
        f"'{folder_id}' in parents and trashed = false "
        "and mimeType contains 'video/'"
    )
    response = (
        drive.files()
        .list(
            q=query,
            orderBy="createdTime",
            pageSize=10,
            fields="files(id, name, size, createdTime)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    files = response.get("files", [])
    print(f"{len(files)} clip(s) waiting in Clips Ready.")
    return files[0] if files else None


def download_clip(drive, file_id, dest):
    request = drive.files().get_media(fileId=file_id, supportsAllDrives=True)
    with io.FileIO(dest, "wb") as handle:
        downloader = MediaIoBaseDownload(handle, request, chunksize=10 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"  download {int(status.progress() * 100)}%")
    print(f"  downloaded {os.path.getsize(dest)} bytes to {dest}")


def gemini_metadata(topic):
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("No GEMINI_API_KEY set; using the file-name fallback.")
        return None

    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": PROMPT.format(topic=topic)}]}],
            "generationConfig": {
                "temperature": 0.8,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    for model in GEMINI_MODELS:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        request = urllib.request.Request(
            url, data=payload, method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            print(f"  Gemini model {model} failed: {exc.code} {detail}")
            continue
        except Exception as exc:  # noqa: BLE001 - metadata must never block publishing
            print(f"  Gemini model {model} failed: {exc}")
            continue

        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            data = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            print(f"  Could not parse the {model} response: {exc}")
            continue

        if data.get("title"):
            print(f"  Metadata generated by {model}.")
            return data

    print("  Every Gemini model failed; using the file-name fallback.")
    return None


def fallback_metadata(topic):
    words = [w for w in re.split(r"[^A-Za-z0-9]+", topic) if len(w) > 1]
    tags = [w.lower() for w in words][:18]
    tags += ["highlights", "all goals", "football", "soccer", "match highlights"]
    return {
        "title": f"{topic} | Highlights & All Goals"[:95],
        "description": (
            f"{topic}\n"
            "Match highlights and all the goals.\n\n"
            "#football #soccer #highlights #allgoals #matchhighlights #goals"
        ),
        "tags": tags,
    }


def clean_metadata(meta):
    title = str(meta.get("title") or "Football Highlights").strip()[:95]

    description = str(meta.get("description") or "").strip()[:4800]
    if "#shorts" not in description.lower():
        description = (description + "\n#Shorts").strip()

    tags = meta.get("tags") or []
    if isinstance(tags, str):
        tags = tags.split(",")
    cleaned = []
    for tag in tags:
        tag = str(tag).strip().lstrip("#")
        if tag and tag.lower() not in [t.lower() for t in cleaned]:
            cleaned.append(tag)
    if "shorts" not in [t.lower() for t in cleaned]:
        cleaned.append("shorts")

    # YouTube rejects a tag list longer than 500 characters in total.
    total = 0
    bounded = []
    for tag in cleaned[:30]:
        total += len(tag) + 1
        if total > 480:
            break
        bounded.append(tag)

    return title, description, bounded


def upload_to_youtube(path, title, description, tags):
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri=YOUTUBE_TOKEN_URI,
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=YOUTUBE_SCOPES,
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": SPORTS_CATEGORY_ID,
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        path, mimetype="video/mp4", resumable=True, chunksize=8 * 1024 * 1024
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"  upload {int(status.progress() * 100)}%")

    return response["id"]


def move_out_of_clips_ready(drive, file_id, clips_folder_id, posted_folder_id):
    """Move the published clip to Posted, so the next run never sees it again."""
    if posted_folder_id:
        drive.files().update(
            fileId=file_id,
            addParents=posted_folder_id,
            removeParents=clips_folder_id,
            fields="id, parents",
            supportsAllDrives=True,
        ).execute()
        print("  Moved the clip to the Posted folder.")
        return

    # No Posted folder configured: trash it instead. Trashing works for an
    # editor, while a permanent delete would need ownership.
    drive.files().update(
        fileId=file_id, body={"trashed": True}, supportsAllDrives=True
    ).execute()
    print("  No POSTED_FOLDER_ID set; moved the clip to the Drive trash.")


def main():
    clips_folder_id = os.environ["CLIPS_FOLDER_ID"].strip()
    posted_folder_id = (os.environ.get("POSTED_FOLDER_ID") or "").strip()

    drive = drive_client()

    clip = pick_next_clip(drive, clips_folder_id)
    if clip is None:
        print("Nothing to publish: the Clips Ready folder is empty. Exiting cleanly.")
        return 0

    print(f"Next clip: {clip['name']}  (id {clip['id']})")
    download_clip(drive, clip["id"], LOCAL_CLIP)

    topic = os.path.splitext(clip["name"])[0].replace("_", " ").strip()
    print(f"Topic read from the file name: {topic}")

    meta = gemini_metadata(topic) or fallback_metadata(topic)
    title, description, tags = clean_metadata(meta)

    print("-" * 60)
    print(f"Title: {title}")
    print(f"Tags:  {', '.join(tags)}")
    print("Description:")
    print(description)
    print("-" * 60)

    video_id = upload_to_youtube(LOCAL_CLIP, title, description, tags)
    print(f"Published: https://youtube.com/watch?v={video_id}")

    # Only after a confirmed upload, so a failed run leaves the clip in place
    # and the next run retries it.
    move_out_of_clips_ready(drive, clip["id"], clips_folder_id, posted_folder_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())

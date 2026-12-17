from __future__ import annotations

import base64
import requests


class GitHubImageManager:
    def __init__(self, token: str, repo: str, branch: str = "main", base_folder: str = "assets/animals"):
        """
        token: GitHub Personal Access Token ที่มีสิทธิ์ Contents (Read & Write)
        repo: รูปแบบ 'owner/repo_name'
        branch: ชื่อ branch เช่น 'main'
        base_folder: โฟลเดอร์หลักเก็บรูปบน GitHub
        """
        self.token = token.strip()
        self.repo = repo.strip()
        self.branch = branch.strip()
        self.base_folder = base_folder.strip("/")
        self.api_base = f"https://api.github.com/repos/{self.repo}/contents"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def list_files(self, folder: str | None = None) -> list[dict]:
        """ดึงรายการไฟล์ในโฟลเดอร์ (คืน list ของ dict ที่มี name, path, sha, download_url)"""
        target_dir = (folder or self.base_folder).strip("/")
        url = f"{self.api_base}/{target_dir}"
        resp = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=20)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            return []
        return [item for item in data if item.get("type") == "file"]

    def search_files(self, keyword: str, folder: str | None = None) -> list[dict]:
        """ค้นหาไฟล์ภาพเดี่ยวตามชื่อไฟล์หรือชื่อสัตว์"""
        kw = (keyword or "").strip().lower()
        files = self.list_files(folder)
        if not kw:
            return files
        return [f for f in files if kw in str(f.get("name", "")).lower() or kw in str(f.get("path", "")).lower()]

    def _get_file_sha(self, file_path: str) -> str | None:
        clean_path = file_path.strip("/")
        url = f"{self.api_base}/{clean_path}"
        resp = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=20)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json().get("sha")

    def upload_file(self, filename: str, file_bytes: bytes, folder: str | None = None, message: str | None = None) -> dict:
        """อัปโหลดหรืออัปเดตไฟล์ภาพเดี่ยวขึ้น GitHub (ต้องเรียกหลังผู้ใช้กดยืนยันแล้ว)"""
        target_dir = (folder or self.base_folder).strip("/")
        clean_name = filename.strip().lstrip("/")
        path = f"{target_dir}/{clean_name}" if target_dir else clean_name
        sha = self._get_file_sha(path)

        payload = {
            "message": message or f"Upload/update image: {clean_name}",
            "content": base64.b64encode(file_bytes).decode("utf-8"),
            "branch": self.branch,
        }
        if sha:
            payload["sha"] = sha

        resp = requests.put(f"{self.api_base}/{path}", headers=self._headers(), json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def delete_file(self, file_path: str, message: str | None = None) -> bool:
        """ลบภาพเดี่ยวบน GitHub ตาม path"""
        clean_path = file_path.strip("/")
        sha = self._get_file_sha(clean_path)
        if not sha:
            return False

        payload = {
            "message": message or f"Delete image: {clean_path}",
            "sha": sha,
            "branch": self.branch,
        }
        resp = requests.delete(f"{self.api_base}/{clean_path}", headers=self._headers(), json=payload, timeout=20)
        resp.raise_for_status()
        return True

    def delete_folder(self, folder: str | None = None) -> int:
        """ลบไฟล์ทั้งหมดในโฟลเดอร์บน GitHub (คืนจำนวนไฟล์ที่ลบสำเร็จ)"""
        files = self.list_files(folder)
        deleted_count = 0
        for f in files:
            fpath = f.get("path")
            if fpath and self.delete_file(fpath, message=f"Delete folder item: {fpath}"):
                deleted_count += 1
        return deleted_count
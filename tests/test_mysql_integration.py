import base64
import io
import os
import unittest
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from accounts import database, router


@unittest.skipUnless(os.environ.get("TEST_MYSQL") == "1", "MySQL integration test not enabled")
class MysqlIntegrationTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.emails = [f"test-{uuid.uuid4().hex}@example.invalid" for _ in range(2)]

    def tearDown(self):
        with database() as connection:
            cursor = connection.cursor()
            try:
                for email in self.emails:
                    cursor.execute("DELETE FROM app_users WHERE email = %s", (email,))
                connection.commit()
            finally:
                cursor.close()
        self.client.close()

    def test_accounts_and_reports_are_isolated(self):
        tokens = []
        for email in self.emails:
            registration = self.client.post("/auth/register", json={
                "name": "Teste", "email": email, "password": "test-password-123"
            })
            self.assertEqual(registration.status_code, 201)
            login = self.client.post("/auth/login", json={"email": email, "password": "test-password-123"})
            self.assertEqual(login.status_code, 200)
            tokens.append(login.json()["token"])

        headers = [{"Authorization": f"Bearer {token}"} for token in tokens]
        image = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(image, format="PNG")
        result = {
            "data_hora_consulta": "2026-12-09T19:25:41.207505-03:00",
            "criterio_busca": {"tipo": "rua", "rua": "Rua de teste"},
            "chuva_ultimas_3h_mm": 3.9,
            "qtd_bueiros": 1,
            "capacidade_escoamento_m3_s": {"min": 0.61, "media": 0.61, "max": 0.61},
            "status": "Pré-alagamento",
            "alagamento": False,
            "probabilidades": {"Alagamento": 0.35, "Pré-alagamento": 0.41},
            "assertividade": 0.41,
            "acuracia_modelo": None,
            "bueiros": [],
            "analise_imagem": {
                "imagem": "teste.jpg", "largura_imagem": 100, "altura_imagem": 100, "quantidade_lixo": 1,
                "confianca_media": 73.14, "percentual_area_ocupada_estimado": 25.0,
                "metrica_area": "Uniao das areas das caixas delimitadoras em relacao a area total da imagem.",
                "deteccoes": [{"classe": "lixo", "confianca": 0.731424,
                               "coordenadas": {"x1": 0.0, "y1": 0.0, "x2": 50.0, "y2": 50.0}}],
            },
            "aviso_lixo": None,
        }
        report = self.client.post("/reports", headers=headers[0], json={
            "status_result": result,
            "image": base64.b64encode(image.getvalue()).decode(),
        })
        self.assertEqual(report.status_code, 201)
        report_id = report.json()["id"]
        history = self.client.get("/reports", headers=headers[0]).json()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["status_result"], result)
        self.assertEqual(float(history[0]["probability"]), 0.35)
        self.assertNotIn("is_demo", history[0])
        self.assertEqual(self.client.get("/reports", headers=headers[1]).json(), [])
        self.assertEqual(self.client.get(f"/reports/{report_id}/image", headers=headers[0]).content, image.getvalue())
        self.assertEqual(self.client.get(f"/reports/{report_id}/image", headers=headers[1]).status_code, 404)
        self.assertEqual(self.client.delete(f"/reports/{report_id}", headers=headers[1]).status_code, 404)
        self.assertEqual(self.client.delete(f"/reports/{report_id}", headers=headers[0]).status_code, 204)
        self.assertEqual(self.client.post("/auth/logout", headers=headers[0]).status_code, 204)
        self.assertEqual(self.client.get("/auth/me", headers=headers[0]).status_code, 401)

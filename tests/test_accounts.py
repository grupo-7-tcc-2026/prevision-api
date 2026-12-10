import base64
import io
import json
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from accounts import current_user, hash_password, router, verify_password


STATUS_RESULT = {
    "data_hora_consulta": "2026-12-09T19:25:41.207505-03:00",
    "criterio_busca": {"tipo": "rua", "rua": "Rua Jacarandá"},
    "chuva_ultimas_3h_mm": 3.9000000000000004,
    "qtd_bueiros": 1,
    "capacidade_escoamento_m3_s": {
        "min": 0.6140115432891593, "media": 0.6140115432891593, "max": 0.6140115432891593,
    },
    "status": "Pré-alagamento",
    "alagamento": False,
    "probabilidades": {
        "Alagamento": 0.35928977396288964, "Não alagamento": 0.23259241267751213,
        "Pré-alagamento": 0.40811781335959824,
    },
    "assertividade": 0.40811781335959824,
    "acuracia_modelo": None,
    "bueiros": [{
        "id_bueiro": 13612, "via": "Rua Jacarandá", "capacidade_escoamento_m3_s": 0.6140115432891593,
    }],
    "analise_imagem": {
        "imagem": "imagemTeste02.jpg",
        "largura_imagem": 4160,
        "altura_imagem": 3120,
        "quantidade_lixo": 1,
        "confianca_media": 73.14,
        "percentual_area_ocupada_estimado": 49.28,
        "metrica_area": "Uniao das areas das caixas delimitadoras em relacao a area total da imagem.",
        "deteccoes": [
            {
                "classe": "lixo",
                "confianca": 0.731424,
                "coordenadas": {"x1": 49.74, "y1": 1544.35, "x2": 4149.57, "y2": 3104.46},
            },
        ],
    },
    "aviso_lixo": None,
}


class FakeConnection:
    def __init__(self):
        self.rows = []

    def cursor(self, dictionary=False):
        return FakeCursor(self)

    def commit(self):
        pass


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.lastrowid = None
        self.result = None

    def execute(self, query, params):
        if query.startswith("INSERT INTO app_reports"):
            user_id, address, probability, image_type, image_data, status_result = params
            self.lastrowid = len(self.connection.rows) + 1
            self.connection.rows.append({
                "id": self.lastrowid, "user_id": user_id, "region": None, "address": address,
                "probability": probability, "is_demo": True, "image_type": image_type,
                "image_data": image_data, "status_result": status_result, "created_at": "2026-12-09T19:30:00",
            })
        elif query.startswith("SELECT id, address"):
            columns = query.split(" FROM ", 1)[0].removeprefix("SELECT ").split(", ")
            self.result = [
                {key: row[key] for key in columns}
                for row in reversed(self.connection.rows) if row["user_id"] == params[0]
            ]
        elif query.startswith("SELECT image_type"):
            self.result = next(
                (row for row in self.connection.rows if row["id"] == params[0] and row["user_id"] == params[1]),
                None,
            )
        else:
            raise AssertionError(f"Unexpected query: {query}")

    def fetchall(self):
        return self.result

    def fetchone(self):
        return self.result

    def close(self):
        pass


class AccountsTests(unittest.TestCase):
    def setUp(self):
        self.connection = FakeConnection()
        self.user_id = 1
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[current_user] = lambda: {"id": self.user_id}

        @contextmanager
        def fake_database():
            yield self.connection

        self.database_patch = patch("accounts.database", fake_database)
        self.database_patch.start()
        self.client = TestClient(app)
        self.addCleanup(self.database_patch.stop)
        self.addCleanup(self.client.close)

    def test_password_hash_uses_unique_salts_and_verifies_password(self):
        first = hash_password("senha de exemplo")
        second = hash_password("senha de exemplo")
        self.assertNotEqual(first, second)
        self.assertTrue(verify_password("senha de exemplo", first))
        self.assertFalse(verify_password("senha incorreta", first))

    def test_report_saves_full_result_and_original_image(self):
        image = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(image, format="PNG")
        response = self.client.post("/reports", json={
            "status_result": STATUS_RESULT,
            "image": base64.b64encode(image.getvalue()).decode(),
        })
        self.assertEqual(response.status_code, 201)
        report_id = response.json()["id"]
        report = self.client.get("/reports").json()[0]
        self.assertEqual(report["status_result"], STATUS_RESULT)
        self.assertEqual(report["probability"], STATUS_RESULT["probabilidades"]["Alagamento"])
        self.assertNotIn("region", report)
        self.assertIsNone(report["address"])
        self.assertNotIn("is_demo", report)
        self.assertEqual(self.client.get(f"/reports/{report_id}/image").content, image.getvalue())

        self.user_id = 2
        self.assertEqual(self.client.get("/reports").json(), [])
        self.assertEqual(self.client.get(f"/reports/{report_id}/image").status_code, 404)

    def test_image_only_result_preserves_nulls_without_fabricating_probability(self):
        result = {
            "data_hora_consulta": STATUS_RESULT["data_hora_consulta"],
            **dict.fromkeys((
                "criterio_busca", "chuva_ultimas_3h_mm", "qtd_bueiros", "capacidade_escoamento_m3_s",
                "status", "alagamento", "probabilidades", "assertividade", "acuracia_modelo", "bueiros",
            )),
            "analise_imagem": {"disponivel": False, "erro": "Modelo de imagem indisponivel."},
            "aviso_lixo": None,
            "aviso_localizacao": "Nenhum bueiro encontrado",
        }
        image = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(image, format="PNG")
        response = self.client.post("/reports", json={
            "status_result": result, "image": base64.b64encode(image.getvalue()).decode(),
        })
        self.assertEqual(response.status_code, 201)
        report = self.client.get("/reports").json()[0]
        self.assertEqual(report["status_result"], result)
        self.assertIsNone(report["probability"])
        self.assertEqual(self.client.get(f"/reports/{response.json()['id']}/image").content, image.getvalue())

    def test_location_only_result_does_not_require_image(self):
        result = {key: value for key, value in STATUS_RESULT.items() if key not in ("analise_imagem", "aviso_lixo")}
        response = self.client.post("/reports", json={"status_result": result})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.client.get("/reports").json()[0]["status_result"], result)
        self.assertEqual(self.client.get(f"/reports/{response.json()['id']}/image").status_code, 404)

    def test_existing_snapshot_does_not_confuse_assertiveness_with_flood_probability(self):
        response = self.client.post("/reports", json={"status_result": STATUS_RESULT})
        self.assertEqual(response.status_code, 201)
        self.connection.rows[0]["probability"] = STATUS_RESULT["assertividade"]
        report = self.client.get("/reports").json()[0]
        self.assertEqual(report["probability"], STATUS_RESULT["probabilidades"]["Alagamento"])
        self.assertEqual(report["status_result"]["assertividade"], STATUS_RESULT["assertividade"])

    def test_legacy_image_analysis_is_converted_and_deprecated_fields_removed(self):
        legacy = {
            **STATUS_RESULT,
            "analise_imagem": {
                "disponivel": True, "tem_lixo": True, "quantidade_lixo": 2, "assertividade": 0.5,
                "metricas_modelo": {"precisao": 0.7}, "confianca_minima": 0.25,
                "imagem": {"largura": 100, "altura": 100},
                "deteccoes": [
                    {"confianca": 0.6, "caixa": {"x1": 0, "y1": 0, "x2": 50, "y2": 50}},
                    {"confianca": 0.4, "caixa": {"x1": 25, "y1": 25, "x2": 75, "y2": 75}},
                ],
            },
        }
        self.connection.rows.append({
            "id": 1, "user_id": self.user_id, "region": None, "address": None, "probability": None,
            "image_type": None, "image_data": None, "status_result": json.dumps(legacy),
            "created_at": "2026-12-09T19:30:00",
        })
        image = self.client.get("/reports").json()[0]["status_result"]["analise_imagem"]
        self.assertEqual(image["percentual_area_ocupada_estimado"], 43.75)
        self.assertEqual(image["confianca_media"], 50.0)
        self.assertEqual(image["largura_imagem"], 100)
        self.assertEqual(image["deteccoes"][0], {
            "classe": "lixo", "confianca": 0.6, "coordenadas": {"x1": 0, "y1": 0, "x2": 50, "y2": 50},
        })
        for removed in ("disponivel", "tem_lixo", "assertividade", "metricas_modelo", "confianca_minima"):
            self.assertNotIn(removed, image)

    def test_report_rejects_missing_result_and_invalid_image(self):
        self.assertEqual(self.client.post("/reports", json={"image": "invalid"}).status_code, 422)
        self.assertEqual(self.client.post("/reports", json={"status_result": {}}).status_code, 422)
        self.assertEqual(self.client.post("/reports", json={
            "status_result": STATUS_RESULT, "image": "invalid",
        }).status_code, 422)
        image = io.BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="BMP")
        self.assertEqual(self.client.post("/reports", json={
            "status_result": STATUS_RESULT, "image": base64.b64encode(image.getvalue()).decode(),
        }).status_code, 422)
        self.assertEqual(self.connection.rows, [])


if __name__ == "__main__":
    unittest.main()

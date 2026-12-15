# iris-mlops

Chaîne CI/CD + MLOps pour une API de classification Iris (FastAPI + scikit-learn),
déployée sur Azure App Service et surveillée avec Prometheus et Grafana.

Pipeline GitHub Actions : `quality` + `tests` -> `sonarqube` -> `training` -> `performance` -> `deploy`.

## 1. Lancer en local

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m app.train              # crée model.joblib et mlflow.db
uvicorn app.main:app --port 8000 # http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Test rapide :

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

## 2. Qualité et tests

```bash
ruff check . --fix && black .
ruff check . && black --check .
python -m pytest -v --cov=app.main --cov-report=xml --junitxml=pytest-report.xml
```

## 3. JMeter en local (optionnel)

```bash
jmeter -n -t performance/test.jmx -l results.jtl -e -o jmeter-report
python performance/check_results.py
```

(Supprimer `jmeter-report/` avant de relancer.)

## 4. Configuration à faire une seule fois

### GitHub
1. Créer le dépôt `iris-mlops`, puis `git init`, `git remote add origin ...`, `git push -u origin main`.
2. `Settings > Secrets and variables > Actions` :
   - Secrets : `SONAR_TOKEN`, `SONAR_HOST_URL`, `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`
   - Variables : `AZURE_WEBAPP_NAME` (ex. `iris-mlops-rihab`), `AZURE_WEBAPP_URL` (ex. `https://iris-mlops-rihab.azurewebsites.net`, sans `/` final)

### SonarQube
- Un serveur sur `localhost:9000` n'est pas joignable depuis un runner GitHub.
  Utiliser SonarQube Cloud (le plus simple), un serveur public ou un runner auto-hébergé.
- Avec SonarQube Cloud, ajouter aussi `sonar.organization=<votre-organisation>` dans `sonar-project.properties`
  et mettre `https://sonarcloud.io` dans `SONAR_HOST_URL`.
- Quality Gate : couverture nouveau code >= 80 %, 0 bug, 0 vulnérabilité, duplication <= 3 %.

### Azure
1. Activer Azure for Students, créer le groupe `rg-iris-mlops`.
2. Créer une Web App : Publish = Code, Runtime = Python 3.11, OS = Linux, plan Free F1 si disponible.
3. `Settings > Configuration` :
   - Startup Command : `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
   - Application setting : `SCM_DO_BUILD_DURING_DEPLOYMENT=true`
4. Authentification OIDC : `Deployment Center` ou une App registration Entra avec un
   *federated credential* (organisation/dépôt `iris-mlops`, branche `main`), puis le rôle
   `Contributor` sur la Web App. Copier client id, tenant id, subscription id dans les secrets GitHub.
5. Si Azure génère un workflow automatique dans `.github/workflows`, le supprimer.

### Monitoring
1. Dans `monitoring/prometheus.yml`, remplacer `VOTRE-HOTE-AZURE.azurewebsites.net` par l'hôte réel.
2. `cd monitoring && docker compose up -d`
3. Prometheus : http://localhost:9090 (page Targets), Grafana : http://localhost:3000 (admin/admin).
4. Source de données Grafana : `http://prometheus:9090`.

## 5. Requêtes PromQL du dashboard

| Panneau | Requête |
|---|---|
| Disponibilité | `up{job="iris-api-azure"}` |
| Prédictions | `sum(iris_predictions_total)` |
| Par classe | `sum by (classe) (iris_predictions_total)` |
| Prédictions/s | `sum(rate(iris_predictions_total[5m]))` |
| Latence moyenne | `sum(rate(http_request_duration_seconds_sum{handler="/predict"}[5m])) / sum(rate(http_request_duration_seconds_count{handler="/predict"}[5m]))` |
| P95 | `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{handler="/predict"}[5m])))` |
| Erreurs 5xx (%) | `100 * sum(rate(http_requests_total{handler="/predict",status=~"5.."}[5m])) / sum(rate(http_requests_total{handler="/predict"}[5m]))` |
| Mémoire | `process_resident_memory_bytes{job="iris-api-azure"}` |

Alertes : `up == 0` pendant 1 min ; P95 > 0,5 s pendant 2 min ; erreurs > 5 % pendant 2 min.

## 6. Expérimentations (partie 11)

| Modification | Job qui échoue |
|---|---|
| Import inutilisé dans `app/main.py` | quality (Ruff) |
| Formatage non conforme | quality (Black) |
| `assert ... == 1` dans un test | tests (Pytest) |
| Couverture ou bug sous le Quality Gate | sonarqube |
| Seuil `best_score < 1.01` dans `train.py` | training |
| Seuil `p95 > 1` dans `check_results.py` | performance |
| Tout corrigé | deploy |

## 7. Écart avec l'énoncé du TP

`app/train.py` ajoute `serialization_format="cloudpickle"` à `mlflow.sklearn.log_model`.
Avec MLflow 3.x récent, le format par défaut (skops) refuse les modèles `RandomForest`
(`Untrusted types: sklearn.tree._tree.Tree`) et l'entraînement échoue sans cette option.

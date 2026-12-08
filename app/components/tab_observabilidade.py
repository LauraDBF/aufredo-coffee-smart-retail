import os
import sqlite3

import pandas as pd
import streamlit as st

from src.model_trainer import OLD_DIR, promote_model_to_production, restore_archived_model
from src.observability_db import DB_PATH, init_db


def render():
    init_db()
    st.header("🏛️ Observabilidade de Modelos")
    st.markdown("Monitore execuções e promova ou restaure modelos com artefatos versionados.")

    with sqlite3.connect(DB_PATH) as conn:
        runs = pd.read_sql_query(
            """
            SELECT id, timestamp, model_name, granularity, mae, rmse, r2, wape,
                   training_time_seconds, params, status, model_path, source, feature_version
            FROM training_runs
            ORDER BY timestamp DESC
            """,
            conn,
        )
        promotions = pd.read_sql_query(
            """
            SELECT p.timestamp, p.action, t.model_name, t.r2, t.source, t.granularity
            FROM model_promotions p
            LEFT JOIN training_runs t ON p.run_id = t.id
            ORDER BY p.timestamp DESC
            """,
            conn,
        )

    st.subheader("Modelo em produção")
    production = runs[runs["status"] == "production"]
    if production.empty:
        st.warning("Nenhum modelo está marcado como produção no registro.")
    else:
        current = production.iloc[0]
        columns = st.columns(5)
        columns[0].metric("Modelo", current["model_name"])
        columns[1].metric("MAE", current["mae"])
        columns[2].metric("RMSE", current["rmse"])
        columns[3].metric("R²", current["r2"])
        columns[4].metric("WAPE", f"{current['wape']}%")
        st.caption(
            f"Fonte: {current['source']} · Granularidade: {current['granularity']} · "
            f"Versão de features: {current['feature_version']}"
        )

    st.divider()
    st.subheader("Histórico de treinamento")
    if runs.empty:
        st.info("Nenhum treinamento registrado.")
    else:
        st.dataframe(
            runs.drop(columns=["model_path"]),
            hide_index=True,
            width="stretch",
        )

        candidates = runs[runs["status"] == "candidate"]
        if not candidates.empty:
            choices = {
                f"{row.model_name} · {row.source} · WAPE {row.wape}% · ID {row.id}": int(row.id)
                for row in candidates.itertuples()
                if pd.notna(row.model_path) and os.path.isfile(row.model_path)
            }
            if choices:
                choice = st.selectbox("Candidato para promoção", list(choices))
                if st.button("Promover para produção", type="primary"):
                    run_id = choices[choice]
                    try:
                        promote_model_to_production(run_id)
                    except (OSError, ValueError, RuntimeError, EOFError, ImportError, sqlite3.Error) as exc:
                        st.error(f"Não foi possível promover o candidato: {exc}")
                    else:
                        st.success(f"Candidato ID {run_id} promovido.")
                        st.rerun()
            else:
                st.warning("Há candidatos sem artefato persistido para promoção.")

    st.divider()
    st.subheader("Rollback")
    archived_models = []
    if os.path.isdir(OLD_DIR):
        for filename in os.listdir(OLD_DIR):
            if not filename.startswith("production_model_") or not filename.endswith(".pkl"):
                continue
            timestamp = filename.removeprefix("production_model_").removesuffix(".pkl")
            metadata_path = os.path.join(OLD_DIR, f"production_metadata_{timestamp}.json")
            if os.path.isfile(metadata_path):
                archived_models.append(filename)

    if not archived_models:
        st.info("Não há versões arquivadas com metadados compatíveis para restaurar.")
    else:
        archive = st.selectbox("Versão arquivada", sorted(archived_models, reverse=True))
        if st.button("Restaurar versão", type="secondary"):
            try:
                restore_archived_model(archive)
            except (OSError, ValueError, RuntimeError, EOFError, ImportError, sqlite3.Error) as exc:
                st.error(f"Rollback não concluído: {exc}")
            else:
                st.success(f"Versão `{archive}` restaurada.")
                st.rerun()

    st.divider()
    st.subheader("Log de promoção e rollback")
    if promotions.empty:
        st.info("Nenhuma ação registrada.")
    else:
        st.dataframe(promotions, hide_index=True, width="stretch")

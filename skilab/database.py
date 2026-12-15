"""Chargement des bases de données (matériaux, topologies lattice, machines).

Les bases sont de simples CSV dans data/. Elles peuvent être remplacées ou
complétées par l'utilisateur depuis l'onglet « Bases de données » de l'appli.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)


@dataclass
class Database:
    """Regroupe les trois tables ; accès par identifiant."""

    materials: pd.DataFrame
    lattices: pd.DataFrame
    machines: pd.DataFrame
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def _memo(self, kind, key, fn):
        k = (kind, key)
        if k not in self._cache:
            self._cache[k] = fn(key)
        return dict(self._cache[k]) if isinstance(self._cache[k], dict) else self._cache[k]

    @classmethod
    def load(cls) -> "Database":
        return cls(_read("materials.csv"), _read("lattices.csv"), _read("machines.csv"))

    # ------------------------------------------------------------------ accès
    def mat(self, mid: str) -> dict:
        return self._memo("mat", mid, self._mat)

    def lat(self, lid: str) -> dict:
        return self._memo("lat", lid, self._lat)

    def machine(self, mid: str) -> dict:
        return self._memo("mach", mid, self._machine)

    def _mat(self, mid: str) -> dict:
        row = self.materials.loc[self.materials["id"] == mid]
        if row.empty:
            raise KeyError(f"Matériau inconnu : {mid}")
        d = row.iloc[0].to_dict()
        E, nu = float(d["E"]), float(d["nu"])
        d["Ez"] = float(d["Ez"]) if pd.notna(d.get("Ez")) else E
        d["G"] = float(d["G"]) if pd.notna(d.get("G")) else E / (2 * (1 + nu))
        d["sigma_z_r"] = float(d["sigma_z_r"]) if pd.notna(d.get("sigma_z_r")) else float(d["sigma_r"])
        d["tau_r"] = float(d["tau_r"]) if pd.notna(d.get("tau_r")) else float(d["sigma_r"]) / np.sqrt(3)
        for k in ("rho", "E", "nu", "sigma_r", "eta"):
            d[k] = float(d[k])
        return d

    def _lat(self, lid: str) -> dict:
        row = self.lattices.loc[self.lattices["id"] == lid]
        if row.empty:
            raise KeyError(f"Topologie inconnue : {lid}")
        return row.iloc[0].to_dict()

    def _machine(self, mid: str) -> dict:
        row = self.machines.loc[self.machines["id"] == mid]
        if row.empty:
            raise KeyError(f"Machine inconnue : {mid}")
        d = row.iloc[0].to_dict()
        d["materiaux"] = str(d["materiaux"]).split(";")
        return d

    def machine_for(self, mat: str, preferred: str | None = None) -> dict | None:
        return self._memo("mfor", (mat, preferred), lambda k: self._machine_for(*k))

    def _machine_for(self, mat: str, preferred: str | None = None) -> dict | None:
        """Machine préférée si elle imprime ce matériau, sinon la première compatible (plus grand volume)."""
        if preferred:
            m = self.machine(preferred)
            if mat in m["materiaux"]:
                return m
        best, vol = None, -1.0
        for mid in self.machines["id"]:
            m = self.machine(mid)
            v = float(m["X"]) * float(m["Y"]) * float(m["Z"])
            if mat in m["materiaux"] and v > vol:
                best, vol = m, v
        return best

    # ------------------------------------------------------------- listes
    def core_materials(self) -> list[str]:
        """Matériaux imprimables pour le noyau (polymères de FA)."""
        return self.materials.loc[self.materials["categorie"] == "polymere_FA", "id"].tolist()

    def woods(self) -> list[str]:
        return self.materials.loc[self.materials["categorie"] == "bois", "id"].tolist()

    def face_materials(self) -> list[str]:
        return self.materials.loc[self.materials["categorie"] == "peau", "id"].tolist()

    def lattice_ids(self, include_solid: bool = True) -> list[str]:
        ids = self.lattices["id"].tolist()
        return ids if include_solid else [i for i in ids if i != "plein"]

    def label(self, kind: str, idx: str) -> str:
        table = {"mat": self.materials, "lat": self.lattices, "mach": self.machines}[kind]
        row = table.loc[table["id"] == idx]
        return str(row.iloc[0]["nom"]) if not row.empty else idx

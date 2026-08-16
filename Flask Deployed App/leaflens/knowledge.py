"""Disease and supplement knowledge base backed by the two CSV files.

Wraps the raw dataframes in a small object with clean lookup helpers so callers
never touch column names or row indices directly.
"""
import pandas as pd

from . import config


class KnowledgeBase:
    def __init__(self, disease_csv=config.DISEASE_CSV, supplement_csv=config.SUPPLEMENT_CSV):
        self.diseases = pd.read_csv(disease_csv, encoding="cp1252")
        self.supplements = pd.read_csv(supplement_csv, encoding="cp1252")

    def disease(self, index):
        row = self.diseases.iloc[index]
        return {
            "name": row["disease_name"],
            "description": row["description"],
            "prevention": row["Possible Steps"],
            "image_url": row["image_url"],
            "is_healthy": index in config.HEALTHY_INDICES,
        }

    def supplement(self, index):
        row = self.supplements.iloc[index]
        return {
            "name": row["supplement name"],
            "image_url": row["supplement image"],
            "buy_link": row["buy link"],
        }

    def disease_name(self, index):
        return self.diseases["disease_name"].iloc[index]

    def all_supplements(self):
        """Every supplement except the 'background' class, for the market page."""
        items = []
        for i in range(len(self.supplements)):
            if i == config.BACKGROUND_INDEX:
                continue
            sup = self.supplement(i)
            items.append({
                "disease": self.disease_name(i),
                "name": sup["name"],
                "image_url": sup["image_url"],
                "buy_link": sup["buy_link"],
                "is_healthy": i in config.HEALTHY_INDICES,
            })
        return items

from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from enum import Enum


class ZoneTypeEnum(Enum):
    introduction = "introduction"
    expose_du_litige = "expose du litige"
    moyen = "moyen"
    motivation = "motivation"
    dispositif = "dispositif"
    moyen_annexe = "moyen annexe"


class Zone(BaseModel):
    start: int = 0
    end: int = 0
    name: ZoneTypeEnum

    def get_text(self, text: str):
        return text[self.start : self.end]


class Introduction(Zone):
    name: ZoneTypeEnum = ZoneTypeEnum.introduction


class ExposeDuLitige(Zone):
    name: ZoneTypeEnum = ZoneTypeEnum.expose_du_litige


class Moyen(Zone):
    name: ZoneTypeEnum = ZoneTypeEnum.moyen


class Motivation(Zone):
    name: ZoneTypeEnum = ZoneTypeEnum.motivation


class Dispositif(Zone):
    name: ZoneTypeEnum = ZoneTypeEnum.dispositif


class MoyenAnnexe(Zone):
    name: ZoneTypeEnum = ZoneTypeEnum.moyen_annexe


class Zones(BaseModel):
    introduction: Introduction | list[Introduction] = Introduction()
    expose_du_litige: ExposeDuLitige | list[ExposeDuLitige] = Field(
        default=ExposeDuLitige(),
        alias="expose du litige",
    )
    moyens: Moyen | list[Moyen] = Moyen()
    motivations: Motivation | list[Motivation] = Motivation()
    dispositif: Dispositif | list[Dispositif] = Dispositif()
    moyens_annexes: MoyenAnnexe | list[MoyenAnnexe] = Field(
        default=MoyenAnnexe(),
        alias="moyens annexes",
    )


def normalize_zone(zone: list[Zone] | Zone | None) -> list[Zone]:
    if zone is None:
        return []
    elif isinstance(zone, list):
        return zone
    else:
        return [zone]


class Decision(BaseModel):
    decision_id: str = Field(..., alias="id")
    decision_date: str
    number: str
    text: str
    zones: Zones | None = None
    chamber: str
    solution: str
    formation: str | None = None
    type: str
    themes: list[str] | None = None

    def add_metadata_to_chunk(
        self,
        chunk: list[str],
        zone_name: str | None = None,
    ) -> str:
        metadata_string = f"IDENTIFIANT: {self.decision_id}, CHAMBRE: {self.chamber}, TYPE: {self.type}, SOLUTION: {self.solution}, FORMATION: {self.formation}"
        if zone_name is not None:
            metadata_string += f", ZONE: {zone_name}"
        return metadata_string + f", TEXT: {' '.join(chunk)}"

    def chunk_zone(
        self,
        zones: Zone | list[Zone] | None,
        chunk_size: int = 400,
        overlap: int = 50,
    ) -> list[str]:
        chunks = []
        for zone in normalize_zone(zone=zones):
            text = zone.get_text(text=self.text)
            chunks.extend(
                [
                    self.add_metadata_to_chunk(
                        c,
                        zone_name=zone.name.value,
                    )
                    for c in chunk_text(
                        text=text,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                ]
            )
        return chunks

    def chunk_decision_text(
        self,
        chunk_size: int = 400,
        overlap: int = 50,
    ) -> list[str]:
        if self.zones is None:
            return [
                self.add_metadata_to_chunk(c)
                for c in chunk_text(
                    text=self.text,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            ]
        chunks = []
        chunks.extend(
            self.chunk_zone(
                zones=self.zones.expose_du_litige,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
        chunks.extend(
            self.chunk_zone(
                zones=self.zones.moyens,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
        chunks.extend(
            self.chunk_zone(
                zones=self.zones.motivations,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
        chunks.extend(
            self.chunk_zone(
                zones=self.zones.dispositif,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

        return chunks


def chunk_text(
    text: str,
    tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained("camembert-base"),
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[list[str]]:
    chunks = []

    tokens = tokenizer.tokenize(text)
    chunks = [
        tokens[max(0, (i * chunk_size - overlap)) : ((i + 1) * chunk_size - overlap)]
        for i in range(int(len(tokens) / chunk_size) + 1)
    ]

    return chunks


if __name__ == "__main__":
    test_text = "A " * 20 + "B " * 20 + "C " * 20

    chunks = chunk_text(
        text=test_text,
        tokenizer=AutoTokenizer.from_pretrained("camembert-base"),
        chunk_size=10,
        overlap=5,
    )

    from pprint import pprint

    pprint(len(chunks))

    for c in chunks:
        print(c)

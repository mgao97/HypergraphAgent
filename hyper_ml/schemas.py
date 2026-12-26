"""Public request models for hyper_ml (Pydantic v2)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    """Node classification training request."""

    model: str = Field(default="hgnn", description="超图卷积模型: hgnn|hgcn|hnhn|unignn")
    hidden: int = Field(default=16, ge=1, le=512, description="隐层维度")
    layers: int = Field(default=2, ge=1, le=5, description="卷积层数")
    dropout: float = Field(default=0.5, ge=0.0, le=0.9, description="dropout 比例")
    lr: float = Field(default=0.05, gt=0.0, le=1.0, description="学习率")
    epochs: int = Field(default=200, ge=1, le=5000, description="最大训练轮数")
    weight_decay: float = Field(default=5e-4, ge=0.0, description="L2 权重衰减")
    patience: int = Field(default=60, ge=1, description="验证集早停耐心值")
    seed: int = Field(default=42, description="随机种子")
    model_id: Optional[str] = Field(default=None, description="模型保存名；缺省自动生成")
    save: bool = Field(default=True, description="是否保存模型工件")
    include_history: bool = Field(default=False, description="返回是否包含逐轮训练历史")


class InferRequest(BaseModel):
    """Node classification inference request."""

    model_id: str = Field(description="已保存的模型标识")
    top_k: int = Field(default=20, ge=1, le=200, description="高置信度预测预览条数")
    include_embeddings: bool = Field(default=False, description="是否返回节点嵌入预览")

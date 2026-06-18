"""
RL症状确认模块
使用强化学习智能体进行多轮问诊，确认症状并映射到证型
"""
import json
import os
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional


class SymptomConfirmationAgent(nn.Module):
    """强化学习症状确认智能体"""
    
    def __init__(self, symptom_dim: int = 50, hidden_dim: int = 128):
        super().__init__()
        self.symptom_dim = symptom_dim
        self.hidden_dim = hidden_dim
        
        # 状态编码器
        self.state_encoder = nn.Sequential(
            nn.Linear(symptom_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 动作（问题）选择网络
        self.action_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, symptom_dim),
            nn.Sigmoid()
        )
        
        # 价值网络（用于置信度估计）
        self.value_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            state: 状态向量（症状确认状态）
            
        Returns:
            action: 动作概率分布（问题选择）
            value: 价值估计（置信度）
        """
        encoded = self.state_encoder(state)
        action = self.action_network(encoded)
        value = self.value_network(encoded)
        return action, value


class RLSymptomConfirmation:
    """RL症状确认系统"""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        初始化RL症状确认系统
        
        Args:
            model_path: 模型路径，如果为None则创建新模型
        """
        # 加载症状到证型映射
        mapping_path = os.path.join(
            os.path.dirname(__file__),
            '../../data/chinese_medicine_dataset/symptom_to_syndrome_mapping.json'
        )
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.symptom_to_syndrome = json.load(f)
        
        # 构建症状索引
        all_symptoms = set()
        for symptoms in self.symptom_to_syndrome.values():
            all_symptoms.update(symptoms)
        self.symptom_list = sorted(list(all_symptoms))
        self.symptom_to_idx = {s: i for i, s in enumerate(self.symptom_list)}
        
        # 构建证型索引
        self.syndrome_list = sorted(list(self.symptom_to_syndrome.keys()))
        self.syndrome_to_idx = {s: i for i, s in enumerate(self.syndrome_list)}
        
        # 初始化智能体
        self.agent = SymptomConfirmationAgent(symptom_dim=len(self.symptom_list))
        self.trained_policy_available = False
        self.policy_meta = {}
        self.last_question_policy = "rule_fallback"
        
        # 优先使用训练好的模型
        rl_model_path = model_path
        if not rl_model_path:
            # 尝试加载默认路径的训练好的RL模型
            default_rl_path = 'models/rl_symptom_confirmation/symptom_confirmation_agent_best.pt'
            if os.path.exists(default_rl_path):
                rl_model_path = default_rl_path
                print(f"加载训练好的RL模型: {rl_model_path}")
        
        if rl_model_path and os.path.exists(rl_model_path):
            try:
                self.agent.load_state_dict(torch.load(rl_model_path, map_location='cpu'))
                print(f"RL模型加载成功: {rl_model_path}")
                self.trained_policy_available = True
                meta_path = os.path.join(os.path.dirname(rl_model_path), 'symptom_confirmation_policy_meta.json')
                if os.path.exists(meta_path):
                    with open(meta_path, 'r', encoding='utf-8') as f:
                        self.policy_meta = json.load(f)
            except Exception as e:
                print(f"警告: RL模型加载失败: {e}，使用未训练的模型")
        else:
            print("警告: 未找到训练好的RL模型，使用未训练的模型（建议先训练模型）")
        
        self.agent.eval()
    
    def confirm_symptoms(
        self,
        initial_symptoms: List[str],
        user_answers: List[Dict[str, bool]],
        max_rounds: int = 5
    ) -> Dict:
        """
        通过问诊确认症状
        
        Args:
            initial_symptoms: 初始症状列表（来自舌象检测或用户自述）
            user_answers: 用户回答列表，格式为 [{"symptom": "症状名", "answer": True/False}, ...]
            max_rounds: 最大问诊轮数
            
        Returns:
            dict: 包含确认的症状、证型、置信度等信息
        """
        # 初始化症状状态
        confirmed_symptoms = set(initial_symptoms)
        
        # 处理用户回答
        for answer in user_answers:
            symptom = answer.get('symptom', '')
            is_confirmed = answer.get('answer', False)
            if is_confirmed:
                confirmed_symptoms.add(symptom)
        
        # 映射到证型
        syndrome_probs = self._map_symptoms_to_syndromes(list(confirmed_symptoms))
        
        # 计算置信度
        confidence = self._calculate_confidence(syndrome_probs, len(confirmed_symptoms))
        
        # 选择最可能的证型
        if syndrome_probs:
            best_syndrome = max(syndrome_probs.items(), key=lambda x: x[1])[0]
        else:
            best_syndrome = None
        
        return {
            'confirmed_symptoms': list(confirmed_symptoms),
            'syndrome': best_syndrome,
            'syndrome_probabilities': syndrome_probs,
            'confidence': confidence,
            'rounds': len(user_answers)
        }
    
    def _map_symptoms_to_syndromes(self, symptoms: List[str]) -> Dict[str, float]:
        """
        将症状映射到证型概率分布
        
        Args:
            symptoms: 症状列表
            
        Returns:
            dict: 证型概率分布
        """
        if not symptoms:
            return {}
        
        syndrome_scores = {}
        
        for syndrome, syndrome_symptoms in self.symptom_to_syndrome.items():
            # 计算匹配的症状数
            matched = sum(1 for s in symptoms if s in syndrome_symptoms)
            total = len(syndrome_symptoms)
            
            if total > 0:
                score = matched / total
                syndrome_scores[syndrome] = score
        
        # 归一化
        total_score = sum(syndrome_scores.values())
        if total_score > 0:
            syndrome_probs = {k: v / total_score for k, v in syndrome_scores.items()}
        else:
            syndrome_probs = {}
        
        return syndrome_probs
    
    def _calculate_confidence(self, syndrome_probs: Dict[str, float], symptom_count: int) -> float:
        """
        计算诊断置信度
        
        Args:
            syndrome_probs: 证型概率分布
            symptom_count: 确认的症状数量
            
        Returns:
            float: 置信度（0-1）
        """
        if not syndrome_probs:
            return 0.0
        
        # 最高概率
        max_prob = max(syndrome_probs.values())
        
        # 症状数量因子（症状越多，置信度越高）
        symptom_factor = min(symptom_count / 5.0, 1.0)
        
        # 综合置信度
        confidence = max_prob * 0.7 + symptom_factor * 0.3
        
        return min(confidence, 1.0)

    def _state_vector(self, confirmed_symptoms: List[str]) -> torch.Tensor:
        state = torch.zeros(len(self.symptom_list), dtype=torch.float32)
        for symptom in confirmed_symptoms:
            if symptom in self.symptom_to_idx:
                state[self.symptom_to_idx[symptom]] = 1.0
        return state

    def _suggest_with_trained_policy(
        self,
        confirmed_symptoms: List[str],
        asked_symptoms: List[str],
    ) -> Optional[str]:
        if not self.trained_policy_available:
            return None
        blocked = set(confirmed_symptoms) | set(asked_symptoms)
        available = [symptom for symptom in self.symptom_list if symptom not in blocked]
        if not available:
            return None
        try:
            with torch.no_grad():
                state = self._state_vector(confirmed_symptoms).unsqueeze(0)
                actions, _ = self.agent(state)
                scores = actions.squeeze(0).cpu().numpy()
            for symptom in blocked:
                if symptom in self.symptom_to_idx:
                    scores[self.symptom_to_idx[symptom]] = -np.inf
            best_idx = int(np.argmax(scores))
            if np.isfinite(scores[best_idx]):
                self.last_question_policy = "trained_info_gain_imitation"
                return self.symptom_list[best_idx]
        except Exception as e:
            print(f"警告: 训练问诊策略推理失败: {e}，回退规则问诊")
        return None
    
    def suggest_next_question(
        self,
        confirmed_symptoms: List[str],
        asked_symptoms: List[str],
        min_questions: int = 1
    ) -> Optional[str]:
        """
        建议下一个问题（根据置信度和最少问题数决定）
        
        Args:
            confirmed_symptoms: 已确认的症状
            asked_symptoms: 已问过的症状
            min_questions: 最少问诊问题数（默认1）
            
        Returns:
            str: 建议询问的症状，如果不需要继续问诊则返回None
        """
        trained_question = self._suggest_with_trained_policy(confirmed_symptoms, asked_symptoms)
        if trained_question:
            return trained_question
        self.last_question_policy = "rule_fallback"

        # 如果还没问够最少问题数，强制继续问诊
        if len(asked_symptoms) < min_questions:
            # 获取可能的证型
            syndrome_probs = self._map_symptoms_to_syndromes(confirmed_symptoms)
            
            if syndrome_probs:
                # 选择最可能的证型
                best_syndrome = max(syndrome_probs.items(), key=lambda x: x[1])[0]
                best_syndrome_symptoms = self.symptom_to_syndrome.get(best_syndrome, [])
                
                # 选择未问过且未确认的症状
                for symptom in best_syndrome_symptoms:
                    if symptom not in asked_symptoms:
                        return symptom
            
            # 如果没有匹配的证型，询问常见症状
            common_symptoms = ['腹胀', '口干', '乏力', '食欲不振', '失眠', '头痛', '胸闷', '心悸']
            for symptom in common_symptoms:
                if symptom not in asked_symptoms:
                    return symptom
        
        # 如果已经问够最少问题数，按正常逻辑
        # 获取可能的证型
        syndrome_probs = self._map_symptoms_to_syndromes(confirmed_symptoms)
        
        if not syndrome_probs:
            # 如果没有匹配的证型，询问常见症状
            common_symptoms = ['腹胀', '口干', '乏力', '食欲不振', '失眠', '头痛', '胸闷', '心悸']
            for symptom in common_symptoms:
                if symptom not in asked_symptoms:
                    return symptom
            return None
        
        # 选择最可能的证型
        best_syndrome = max(syndrome_probs.items(), key=lambda x: x[1])[0]
        best_syndrome_symptoms = self.symptom_to_syndrome.get(best_syndrome, [])
        
        # 选择未问过且未确认的症状
        for symptom in best_syndrome_symptoms:
            if symptom not in asked_symptoms and symptom not in confirmed_symptoms:
                return symptom
        
        return None

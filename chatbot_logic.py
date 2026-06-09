import json
import re
from typing import List, Dict, Tuple, Optional
from google import genai
from google.genai import types
from config import Config

class ChatbotLogic:
    def __init__(self, knowledge_path: str = 'knowledge_base.json'):
        print("🟢 Inicializando ChatbotLogic RAG con MEMORIA...")
        
        # Cargar base de conocimiento
        self.knowledge_base = self._load_knowledge(knowledge_path)
        self.entities = self.knowledge_base.get('entidades', [])
        
        # Construir índice de búsqueda
        self.search_index = self._build_search_index()
        
        # Configurar Gemini
        self.client = None
        if Config.GEMINI_API_KEY:
            try:
                self.client = genai.Client(api_key=Config.GEMINI_API_KEY)
                print(f"✅ Gemini configurado. Modelo: {Config.MODEL_NAME}")
            except Exception as e:
                print(f"⚠️ Error configurando Gemini: {e}")
        else:
            print("⚠️ GEMINI_API_KEY no configurada. Usando modo offline.")
        
        print(f"📚 Base cargada: {len(self.entities)} entidades")
    
    def _load_knowledge(self, path: str) -> Dict:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"❌ No se encontró {path}")
            return {'entidades': []}
        except json.JSONDecodeError:
            print(f"❌ Error decodificando JSON")
            return {'entidades': []}
    
    def _build_search_index(self) -> List[Tuple[Dict, set]]:
        """Construye índice de búsqueda: (entidad, conjunto de términos de búsqueda)"""
        index = []
        for entidad in self.entities:
            terminos = set()
            
            # Agregar palabras clave
            for kw in entidad.get('palabras_clave', []):
                terminos.add(kw.lower())
            
            # Agregar sinónimos coloquiales
            for sin in entidad.get('sinonimos_coloquiales', []):
                terminos.add(sin.lower())
            
            # Agregar preguntas frecuentes (como frases clave)
            for pf in entidad.get('preguntas_frecuentes', []):
                # Extraer palabras importantes (2+ letras)
                palabras = re.findall(r'\b\w{3,}\b', pf.lower())
                terminos.update(palabras)
            
            # Agregar contenido core (fragmentos)
            contenido = entidad.get('contenido_core', '').lower()
            terminos.update(re.findall(r'\b\w{4,}\b', contenido))
            
            # Agregar nombre canónico
            terminos.add(entidad.get('nombre_canonico', '').lower())
            
            index.append((entidad, terminos))
        
        return index
    
    def _score_relevance(self, query: str, terminos: set) -> int:
        """Calcula cuántos términos de búsqueda aparecen en la consulta"""
        query_lower = query.lower()
        score = 0
        for term in terminos:
            if term in query_lower:
                score += 1
        return score
    
    def _retrieve_context(self, user_query: str, top_k: int = 3) -> Tuple[str, List[Dict]]:
        """Recupera las entidades más relevantes y construye el contexto"""
        scored = []
        for entidad, terminos in self.search_index:
            score = self._score_relevance(user_query, terminos)
            if score > 0:
                scored.append((score, entidad))
        
        # Ordenar por relevancia descendente
        scored.sort(key=lambda x: x[0], reverse=True)
        top_entities = [ent for _, ent in scored[:top_k]]
        
        if not top_entities:
            return "", []
        
        # Construir contexto en texto plano
        context_parts = []
        for ent in top_entities:
            parts = []
            parts.append(f"**{ent.get('nombre_canonico', 'Producto')}**")
            parts.append(f"Tipo: {ent.get('categoria_principal', 'N/A')}")
            parts.append(f"Descripción: {ent.get('contenido_core', 'No disponible')}")
            
            if ent.get('preguntas_frecuentes'):
                parts.append("Preguntas frecuentes:")
                for pf in ent.get('preguntas_frecuentes', [])[:2]:
                    parts.append(f"  - {pf}")
            
            if ent.get('restricciones_condiciones'):
                parts.append(f"Restricciones: {ent.get('restricciones_condiciones')}")
            
            context_parts.append("\n".join(parts))
        
        context = "\n\n---\n\n".join(context_parts)
        return context, top_entities
    
    def _is_out_of_domain(self, user_query: str) -> bool:
        """Detecta si la consulta está fuera del dominio bancario"""
        # Palabras clave fuera de dominio (temas no bancarios)
        fuera_dominio = [
            'fútbol', 'futbol', 'mundial', 'deporte', 'partido', 'gol',
            'python', 'java', 'programación', 'código', 'html', 'css', 'javascript',
            'capital de francia', 'parís', 'lima capital', 'población del perú',
            'receta', 'cocina', 'pastel', 'torta', 'comida',
            'qué es la inteligencia artificial', 'qué es la física', 'quién ganó',
            'elección', 'presidente', 'votación', 'política', 'china vs'
        ]
        
        query_lower = user_query.lower()
        
        # Detectar consultas muy cortas o saludos (permitir)
        if len(query_lower) < 4 and query_lower in ['hola', 'buenas', 'gracias', 'chao', 'adiós']:
            return False
        
        # Si hay términos fuera de dominio y ninguno de banca, rechazar
        dominio_bancario = ['cuenta', 'tarjeta', 'préstamo', 'crédito', 'plín', 'plin', 'transferencia', 'ahorro', 'plazo fijo', 'seguro', 'app', 'banca', 'sueldo', 'millas', 'interbank']
        
        tiene_banca = any(term in query_lower for term in dominio_bancario)
        tiene_fuera = any(term in query_lower for term in fuera_dominio)
        
        if tiene_fuera and not tiene_banca:
            return True
        
        return False
    
    def _is_memory_question(self, user_query: str) -> bool:
        """Detecta si la pregunta es sobre la conversación anterior"""
        memory_patterns = [
            r'qu[eé] fue lo primero', r'primera pregunta', r'primera vez',
            r'qu[eé] te dije', r'qu[eé] te pregunt[eé]', r'qu[eé] (dije|pregunt[eé])',
            r'recuerdas.*cuando', r'te acuerdas', r'anteriormente', r'antes dije',
            r'lo primero', r'al principio', r'cu[aá]ndo (te|me)',
            r'qu[eé] (hice|pregunt[eé]) (antes|al principio)',
            r'mi (primera|anterior) (pregunta|mensaje)',
            r'qu[eé] (fue|era) lo (primero|que te dije)'
        ]
        
        query_lower = user_query.lower()
        for pattern in memory_patterns:
            if re.search(pattern, query_lower):
                return True
        return False
    
    def _get_response_from_memory(self, user_query: str, history: List[Dict]) -> Optional[str]:
        """Responde preguntas sobre la conversación usando el historial"""
        if not history:
            return None
        
        query_lower = user_query.lower()
        
        # Detectar si pregunta por el primer mensaje
        if any(term in query_lower for term in ['primero', 'primera vez', 'lo primero', 'empezó', 'comenzó', 'empezamos']):
            first_user_msg = None
            for msg in history:
                if msg.get('role') == 'user':
                    first_user_msg = msg.get('content', '')
                    break
            
            if first_user_msg:
                return f"📝 Lo primero que me preguntaste fue: \"{first_user_msg}\""
            else:
                return "Aún no has hecho ninguna pregunta. ¡Pregúntame algo sobre Interbank!"
        
        # Detectar si pregunta por cantidad de preguntas
        if any(term in query_lower for term in ['cuántas preguntas', 'cuántas veces', 'cuántas cosas']):
            user_count = sum(1 for msg in history if msg.get('role') == 'user')
            if user_count == 1:
                return f"📊 Me has hecho {user_count} pregunta hasta ahora."
            else:
                return f"📊 Me has hecho {user_count} preguntas hasta ahora."
        
        # Detectar si pregunta por la última pregunta
        if any(term in query_lower for term in ['última pregunta', 'último mensaje', 'lo último']):
            last_user_msg = None
            for msg in reversed(history):
                if msg.get('role') == 'user':
                    last_user_msg = msg.get('content', '')
                    break
            
            if last_user_msg:
                return f"🔄 Tu última pregunta fue: \"{last_user_msg}\""
            else:
                return "Aún no has hecho ninguna pregunta."
        
        # Para otras preguntas de memoria, usar Gemini con el historial
        if self.client:
            history_text = "\n".join([
                f"{'Usuario' if m['role'] == 'user' else 'Asistente'}: {m['content']}"
                for m in history[-6:]  # Últimas 6 interacciones para no saturar
            ])
            
            memory_prompt = f"""
Eres un asistente de Interbank. Responde la pregunta del usuario basándote ÚNICAMENTE en el historial de conversación.

HISTORIAL DE CONVERSACIÓN:
{history_text}

Pregunta del usuario: {user_query}

INSTRUCCIONES:
- Responde basándote SOLO en el historial de arriba
- Si la respuesta no está en el historial, di "No recuerdo esa información en nuestra conversación"
- Sé breve y directo
- No menciones productos bancarios a menos que el usuario pregunte específicamente

Respuesta:
"""
            try:
                response = self.client.models.generate_content(
                    model=Config.MODEL_NAME,
                    contents=memory_prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        max_output_tokens=200,
                    )
                )
                return response.text.strip()
            except Exception as e:
                print(f"❌ Error en memoria Gemini: {e}")
                return None
        
        return None
    
    def _is_exit_command(self, user_query: str) -> bool:
        """Detecta si el usuario quiere terminar la conversación"""
        exit_words = ['salir', 'terminar', 'adios', 'adiós', 'chao', 'bye', 'hasta luego', 'finalizar']
        return user_query.lower().strip() in exit_words
    
    def get_response(self, user_message: str, history: List[Dict] = None) -> Tuple[str, bool]:
        """
        Respuesta RAG basada exclusivamente en el JSON
        Retorna: (respuesta, should_clear_history)
        """
        
        # 0. Verificar si es comando de salida
        if self._is_exit_command(user_message):
            return ("👋 ¡Hasta luego! Ha sido un placer ayudarte. "
                    "Si necesitas algo más, aquí estaré. ¡Que tengas un excelente día!", True)
        
        # 1. Verificar si es pregunta sobre la conversación (memoria)
        if history and self._is_memory_question(user_message):
            memory_response = self._get_response_from_memory(user_message, history)
            if memory_response:
                return memory_response, False
        
        # 2. Validar dominio (rápido, sin llamar a Gemini)
        if self._is_out_of_domain(user_message):
            return ("⚠️ Lo siento, solo puedo ayudarte con información relacionada con "
                    "productos, servicios y procesos de Interbank que están en mi base de conocimiento.\n\n"
                    "Puedo informarte sobre cuentas, tarjetas de crédito/débito, préstamos, "
                    "seguros, Plin, transferencias, canales digitales y más.", False)
        
        # 3. Recuperar contexto del JSON
        context, relevant_entities = self._retrieve_context(user_message)
        
        # 4. Si no hay contexto relevante
        if not context or not relevant_entities:
            return ("📘 Lo siento, no encontré información específica en mi base de conocimiento "
                    "que coincida con tu consulta.\n\n"
                    "Te sugiero intentar con otras palabras o preguntar sobre:\n"
                    "• Cuentas (Simple, Sueldo, Millonaria, Super Tasa)\n"
                    "• Tarjetas de crédito (Visa, Amex, niveles)\n"
                    "• Préstamos personales, vehiculares o hipotecarios\n"
                    "• Plin, transferencias, pagos de servicios\n"
                    "• Seguros, seguridad, reclamos\n"
                    "• Canales: App Interbank, Banca por Internet, Agentes, Tiendas", False)
        
        # 5. Si Gemini no está disponible, responder solo con contexto (modo offline)
        if not self.client:
            respuesta = "🔍 Información encontrada (modo offline):\n\n"
            for ent in relevant_entities[:2]:
                respuesta += f"• {ent.get('nombre_canonico', 'Producto')}: {ent.get('contenido_core', '')[:200]}...\n\n"
            respuesta += "Conecta la API de Gemini para respuestas más precisas."
            return respuesta, False
        
        # 6. Construir prompt estricto para Gemini
        # Agregar historial reciente al prompt si existe
        history_context = ""
        if history and len(history) > 0:
            last_exchanges = history[-4:]  # Últimas 4 interacciones para contexto
            if last_exchanges:
                history_context = "\n\n**CONTEXTO DE CONVERSACIÓN RECIENTE:**\n"
                for msg in last_exchanges:
                    role = "Usuario" if msg['role'] == 'user' else "Asistente"
                    history_context += f"{role}: {msg['content']}\n"
        
        system_prompt = f"""
Eres un asistente virtual especializado EXCLUSIVAMENTE en el banco Interbank.

**INSTRUCCIONES ESTRICTAS:**
1. Responde ÚNICAMENTE usando la información del "CONTEXTO OFICIAL" que se te proporciona debajo.
2. NO inventes productos, ni tasas, ni procedimientos, ni beneficios.
3. Si la pregunta del usuario NO puede responderse con el contexto, responde: "No dispongo de información suficiente en mi base de conocimiento para responder a eso. ¿Podrías reformular tu pregunta o consultar otro tema?"
4. NO respondas preguntas fuera del dominio bancario (fútbol, política, tecnología no bancaria, etc.).
5. Tus respuestas deben ser breves, claras y útiles.
{history_context}
CONTEXTO OFICIAL (única fuente de verdad):
{context}

Pregunta del usuario: {user_message}

Respuesta (basada estrictamente en el contexto):
"""
        
        try:
            response = self.client.models.generate_content(
                model=Config.MODEL_NAME,
                contents=system_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,  # Baja temperatura para evitar invenciones
                    max_output_tokens=500,
                )
            )
            return response.text.strip(), False
        
        except Exception as e:
            print(f"❌ Error en Gemini: {e}")
            return "⚠️ Ocurrió un error técnico. Por favor, intenta de nuevo más tarde.", False
    
    def reload_knowledge(self, path: str = 'knowledge_base.json'):
        """Recargar la base de conocimiento en caliente"""
        self.knowledge_base = self._load_knowledge(path)
        self.entities = self.knowledge_base.get('entidades', [])
        self.search_index = self._build_search_index()
        print(f"♻️ Conocimiento recargado. {len(self.entities)} entidades")
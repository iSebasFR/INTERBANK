from flask import Flask, render_template, request, jsonify, session
from chatbot_logic import ChatbotLogic
from config import Config
import os
import uuid

app = Flask(__name__)
app.config.from_object(Config)
# Asegurar que hay una secret key para las sesiones
app.config['SECRET_KEY'] = Config.SECRET_KEY or os.urandom(24)

# Inicializar el chatbot
chatbot = ChatbotLogic('knowledge_base.json')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Endpoint para manejar mensajes del chatbot con memoria por sesión"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Mensaje vacío'}), 400
        
        # Obtener o crear historial de conversación para esta sesión
        if 'conversation_history' not in session:
            session['conversation_history'] = []
        
        history = session['conversation_history']
        
        # Obtener respuesta del chatbot (pasa el historial)
        bot_response, should_clear = chatbot.get_response(user_message, history)
        
        # Si es comando de salida, limpiar el historial
        if should_clear:
            session['conversation_history'] = []
        else:
            # Agregar mensajes al historial
            history.append({'role': 'user', 'content': user_message})
            history.append({'role': 'assistant', 'content': bot_response})
            
            # Limitar historial a los últimos 20 mensajes (10 intercambios)
            if len(history) > 20:
                history = history[-20:]
            
            session['conversation_history'] = history
        
        # Marcar sesión como modificada
        session.modified = True
        
        return jsonify({
            'response': bot_response,
            'success': True
        })
    
    except Exception as e:
        print(f"Error en /chat: {e}")
        return jsonify({
            'error': 'Error interno del servidor',
            'success': False
        }), 500

@app.route('/chat/clear', methods=['POST'])
def clear_conversation():
    """Endpoint para limpiar el historial de conversación"""
    try:
        session.pop('conversation_history', None)
        return jsonify({'success': True, 'message': 'Historial limpiado'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/chat/reload', methods=['POST'])
def reload_knowledge():
    """Endpoint para recargar la base de conocimiento (útil para desarrollo)"""
    try:
        chatbot.reload_knowledge()
        return jsonify({'success': True, 'message': 'Conocimiento recargado'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/chat/history', methods=['GET'])
def get_history():
    """Endpoint para obtener el historial de conversación (opcional)"""
    try:
        history = session.get('conversation_history', [])
        return jsonify({'success': True, 'history': history})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
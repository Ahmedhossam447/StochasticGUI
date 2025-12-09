import streamlit as st
import pandas as pd
import numpy as np
import random
import plotly.express as px

# ========== Game Logic ==========
# Global Settings
NUM_SQUARES = 100
ABSORBING = 100
ladders = {3: 22, 5: 8, 11: 26, 20: 29, 27: 56, 40: 59, 83: 99}
snakes = {17: 4, 19: 7, 21: 9, 54: 34, 62: 28, 84: 17, 97: 20}
BOARD_SPECIALS = {**ladders, **snakes}

class MultiplayerGame:
    def __init__(self, ladders, snakes, first_mover='A', dice_count=1):
        self.NUM_SQUARES = 100
        self.ABSORBING = 100
        self.board_specials = {**ladders, **snakes}
        self.player_A = 0
        self.player_B = 0
        self.current_turn = first_mover
        self.dice_count = dice_count
        self.move_history = []

    def roll_dice(self):
        return sum([random.randint(1, 6) for _ in range(self.dice_count)])

    def apply_move(self, position, roll):
        if position == self.ABSORBING: return self.ABSORBING
        next_pos = position + roll
        if next_pos >= self.NUM_SQUARES: return self.ABSORBING
        return self.board_specials.get(next_pos, next_pos)

    def play_game(self):
        turn_count = 0
        while turn_count < 1000:
            turn_count += 1
            roll = self.roll_dice()
            player_name = self.current_turn
            old_pos = self.player_A if player_name == 'A' else self.player_B

            if player_name == 'A':
                self.player_A = self.apply_move(self.player_A, roll)
                new_pos = self.player_A
            else:
                self.player_B = self.apply_move(self.player_B, roll)
                new_pos = self.player_B

            self.move_history.append({
                "Turn": turn_count, "Player": player_name,
                "Roll": roll, "From": old_pos, "To": new_pos
            })

            if new_pos == 100:
                return player_name, turn_count
            self.current_turn = 'B' if self.current_turn == 'A' else 'A'
        return 'None', turn_count

    def get_game_stats(self):
        return self.move_history

def run_monte_carlo_simulation(num_episodes, dice_count=1):
    turns = []
    winners = []
    for _ in range(num_episodes):
        # Pass dice_count to the game
        g = MultiplayerGame(ladders, snakes, dice_count=dice_count)
        winner, t = g.play_game()
        turns.append(t)
        winners.append(winner)
    return turns, winners

def build_transition_matrix(ladders, snakes):
    # Note: Matrix is kept for 1 Die standard rules for visualization clarity
    P = np.zeros((101, 101))
    for state in range(1, 101):
        if state == 100:
            P[state, state] = 1
            continue
        for roll in range(1, 7):
            next_s = state + roll
            if next_s > 100: next_s = 100
            else: next_s = BOARD_SPECIALS.get(next_s, next_s)
            P[state, next_s] += 1/6
    return P

# ========== Streamlit App ==========
st.set_page_config(
    layout="wide",
    page_title="Snake & Ladder Simulator 🎲",
    page_icon="🎲"
)


st.markdown("""
<style>
    .stApp {background-color: #f8f9fa;}
    h1 {color: #1e3a8a;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 10px rgba(0,0,0,0.1);}
    div[data-testid="stExpander"] {border: none; box-shadow: none;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def cached_simulation(sims, dice_n):
    """Run simulation and cache results"""
    turns, winners = run_monte_carlo_simulation(sims, dice_count=dice_n)
    return turns, winners


st.title("🎲 Snake & Ladder: Probabilistic Analysis")
st.markdown("### A Data Science Approach to a Classic Game")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")



    st.markdown("---")
    sims = st.slider("Monte Carlo Simulations", 100, 5000, 1000, step=100)
    start_player = st.radio("Who starts first?", ["Player A", "Player B"])

    st.markdown("---")
    st.subheader("🧪 Sensitivity Check")
    dice_option = st.selectbox("Number of Dice", [1, 2], help="Change rules to see impact on game speed.")


tab1, tab2, tab3, tab4 = st.tabs(["📊 Simulation Analytics", "🧮 Markov Chain Matrix", "🎮 Live Gameplay", "📘 Math Theory"])

# Tab 1
with tab1:
    st.header(f"Monte Carlo Analysis ({dice_option} Dice)")

    if st.button("🚀 Run Simulation"):
        with st.spinner(f'Simulating {sims} games...'):
            turns, winners = cached_simulation(sims, dice_option)

            # --- Metrics Row ---
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Avg Turns to Win", f"{np.mean(turns):.2f}")
            col2.metric("Min Turns (Luckiest)", f"{min(turns)}")
            col3.metric("Max Turns (Unluckiest)", f"{max(turns)}")
            col4.metric("Player A Win Rate", f"{(winners.count('A')/sims)*100:.1f}%")


            c1, c2 = st.columns([2, 1])

            with c1:
                fig_turns = px.histogram(turns, nbins=40,
                                       title=f"Distribution of Game Duration ({sims} Episodes)",
                                       labels={'value': 'Turns to Win'},
                                       color_discrete_sequence=['#3b82f6'])
                fig_turns.add_vline(x=np.mean(turns), line_dash="dash", line_color="red", annotation_text="Mean")
                st.plotly_chart(fig_turns, use_container_width=True)

            with c2:
                df_wins = pd.DataFrame(winners, columns=['Winner'])
                fig_pie = px.pie(df_wins, names='Winner', title="Win Probability",
                               color='Winner', color_discrete_map={'A':'#3b82f6', 'B':'#ef4444'})
                st.plotly_chart(fig_pie, use_container_width=True)

            # --- Data Export ---
            st.markdown("---")
            df_results = pd.DataFrame({'Game_ID': range(1, sims+1), 'Winner': winners, 'Turns': turns})
            csv = df_results.to_csv(index=False).encode('utf-8')

            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name='snake_ladder_simulation.csv',
                mime='text/csv',
            )

# ---------- Tab 2: Transition Matrix ----------
with tab2:
    st.header("Markov Transition Matrix (Standard Rules)")
    st.markdown("""
    This heatmap represents the probability $P_{ij}$ of moving from Square $i$ to Square $j$.
    * **Diagonal:** No movement (impossible in this version).
    * **Jumps:** Notice the distant yellow dots representing Snakes and Ladders.
    """)

    P = build_transition_matrix(ladders, snakes)
    fig = px.imshow(P, labels=dict(x="Target Square", y="Current Square", color="Prob"),
                    color_continuous_scale='Viridis', origin='lower')
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

# ---------- Tab 3: Live Game ----------
with tab3:
    st.header("🎮 Interactive Live Game")

    col_game, col_log = st.columns([1, 2])

    with col_game:
        st.write(f"Click to play a match using **{dice_option} Dice**.")
        if st.button("🎲 Play New Game"):
            game = MultiplayerGame(ladders, snakes, first_mover='A' if start_player == "Player A" else 'B', dice_count=dice_option)
            winner, total_turns = game.play_game()

            st.balloons()
            if winner == 'A':
                st.success(f"🏆 Player A Wins in {total_turns} turns!")
            else:
                st.error(f"🏆 Player B Wins in {total_turns} turns!")

            st.session_state['history'] = game.get_game_stats()

    with col_log:
        if 'history' in st.session_state:
            df = pd.DataFrame(st.session_state['history'])
            st.subheader("Race Progress")
            fig_race = px.line(df, x='Turn', y='To', color='Player', markers=True,
                             color_discrete_map={'A':'blue', 'B':'red'})
            st.plotly_chart(fig_race, use_container_width=True)

            with st.expander("📜 View Detailed Game Log"):
                st.dataframe(df, use_container_width=True)

# ---------- Tab 4: Math Theory (The New Addition) ----------
with tab4:
    st.header("📘 Mathematical Foundation")
    st.markdown("### 1. Absorbing Markov Chains")
    st.markdown("""
    We model the Snake and Ladder game as an **Absorbing Markov Chain** because the game ends once a player reaches square 100.
    The state space is $S = \{1, 2, ..., 100\}$.
    """)

    st.markdown("### 2. The Transition Matrix ($P$)")
    st.markdown("The probability of moving from state $i$ to state $j$ is defined as:")

    st.latex(r'''
    P_{ij} = P(X_{t+1} = j \mid X_t = i)
    ''')

    st.markdown("""
    For a single die, the probability of rolling any number $k \in \{1..6\}$ is $1/6$.
    However, Snakes and Ladders modify the destination:
    """)

    st.latex(r'''
    \text{If } i+k \text{ lands on a ladder/snake start, } j = \text{End Position}
    ''')

    st.markdown("### 3. Expected Number of Moves ($E$)")
    st.markdown("To calculate the theoretical expected turns to win, we arrange the matrix in canonical form and compute the **Fundamental Matrix** ($N$):")

    st.latex(r'''
    N = (I - Q)^{-1}
    ''')

    st.markdown("""
    Where:
    * $I$ is the Identity Matrix.
    * $Q$ is the matrix of transient states (1 to 99).
    * The expected steps vector $t$ is given by $t = N \times \mathbf{1}$.
    """)

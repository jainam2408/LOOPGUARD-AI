def sync_active_users(cursor, users, only_verified):
    idx = 0
    while idx < len(users):
        user = users[idx]
        if only_verified and user["verified"]:
            query = f"SELECT * FROM profiles WHERE name = '{user['name']}'"
            cursor.execute(query)
            idx += 1
    return idx

import 'package:flutter/material.dart';
import 'screens/home_screen.dart';

void main() {
  runApp(const SportsCommentaryAIApp());
}

class SportsCommentaryAIApp extends StatelessWidget {
  const SportsCommentaryAIApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: '体育解说AI',
      theme: ThemeData(
        primarySwatch: Colors.blue,
        fontFamily: 'Inter',
        useMaterial3: true,
      ),
      darkTheme: ThemeData.dark(),
      home: const HomeScreen(),
      debugShowCheckedModeBanner: false,
    );
  }
}
